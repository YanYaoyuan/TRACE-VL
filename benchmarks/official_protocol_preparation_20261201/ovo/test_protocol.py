"""Draft CPU contracts only. Not executed on the authoring PC."""
import ast
import copy
import importlib.util
from pathlib import Path

import pytest

import protocol


def rows():
    result = [{"id": "mc_" + task, "video": "source.mp4", "task": task,
               "question": "Which side?", "options": ["left", "right"], "gt": 0, "realtime": 1.2}
              for task in (*protocol.BACKWARD, *protocol.REALTIME)]
    result.extend([
        {"id": "rec", "video": "source.mp4", "task": "REC", "activity": "turn",
         "test_info": [{"realtime": .2, "count": 1}, {"realtime": .8, "count": 12}]},
        {"id": "ssr", "video": "source.mp4", "task": "SSR",
         "test_info": [{"realtime": .7, "step": "open the box", "type": 0}]},
        {"id": "crr", "video": "source.mp4", "task": "CRR", "question": "Where is it?",
         "test_info": [{"realtime": .4, "type": 1}]},
    ])
    return result


def predictions(population, response="A"):
    return [{"decision_id": item.decision_id, "response": response} for item in population.decisions]


def official_prompt_builder(adapter):
    """Execute only the authenticated upstream build_prompt method in tests."""
    source = Path(protocol.__file__).with_name("upstream") / "utils/OVOBench.py"
    tree = ast.parse(source.read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OVOBenchOffline")
    function = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "build_prompt")
    namespace = dict(adapter.templates)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["build_prompt"]


def test_prompts_match_pinned_actual_upstream_method_and_labels_never_enter_decisions():
    adapter = protocol.OVOProtocol()
    original = rows()
    population = adapter.expand_rows(original)
    build = official_prompt_builder(adapter)
    for item in population.decisions:
        row = original[item.parent_index]
        expected = build(None, task=item.task, question=row.get("question"), options=row.get("options"),
                         _anno_=row, index=item.poll_index)
        assert item.prompt == expected
        assert not {"gt", "count", "type", "test_info", "gold", "answer"}.intersection(vars(item))
    changed = copy.deepcopy(original)
    for row in changed:
        if row["task"] in protocol.FORWARD:
            for poll in row["test_info"]:
                poll["count" if row["task"] == "REC" else "type"] = 987
        else:
            row["gt"] = 1
    assert adapter.expand_rows(changed).decisions == population.decisions


@pytest.mark.parametrize("task,response,gold,expected", [
    ("EPM", "Answer: B", "A", 1), ("EPM", "a", "A", 0), ("EPM", None, "A", 0),
    ("REC", "1 or 2", 12, 1), ("REC", "2.0", 2, 0), ("REC", "none", 0, 0),
    ("SSR", "N", 0, 1), ("SSR", " N ", 0, 0), ("SSR", "Nope", 0, 1),
    ("SSR", "Yesterday", 1, 1), ("SSR", "yes", 1, 0), ("CRR", "Y", 1, 1),
    ("CRR", "No, not yet", 0, 1), ("CRR", None, 0, 0),
])
def test_literal_upstream_raw_scoring_semantics(task, response, gold, expected):
    assert protocol.exact_raw_score(task, response, gold) == expected


def test_full_coverage_nulls_and_task_category_macros_are_not_parent_or_question_average():
    population = protocol.OVOProtocol().expand_rows(rows())
    values = []
    for item in population.decisions:
        response = "B" if item.task == "EPM" else "A"
        if item.task == "REC":
            response = "1"
        elif item.task == "SSR":
            response = None
        elif item.task == "CRR":
            response = "Yes"
        values.append({"decision_id": item.decision_id, "response": response})
    result = protocol.score_complete(population, values)
    assert result["null_responses"] == 1 and result["per_task"]["REC"]["decisions"] == 2
    assert result["category_task_macro_percent"] == pytest.approx({"backward": 200 / 3, "realtime": 100., "forward": 50.})
    assert result["official_formula_overall_percent"] == pytest.approx((200 / 3 + 100 + 50) / 3)
    assert result["official_formula_overall_percent"] != pytest.approx(1000 / 13)
    assert result["official_ready"] is False
    partial = protocol.OVOProtocol().expand_rows(rows()[:1])
    assert protocol.score_complete(partial, predictions(partial))["official_formula_overall_percent"] is None


def test_scorer_matches_actual_upstream_poll_scores_and_result_bundle_preserves_order_without_mutation():
    adapter = protocol.OVOProtocol()
    original = rows()
    before = copy.deepcopy(original)
    population = adapter.expand_rows(original)
    response_by_task = {"REC": "1 or 2", "SSR": "No", "CRR": "Y"}
    values = [{"decision_id": item.decision_id, "response": response_by_task.get(item.task, "A")}
              for item in population.decisions]
    bundle = protocol.upstream_result_bundle(population, values)
    source = Path(protocol.__file__).with_name("upstream") / "utils/OVOBenchScore.py"
    spec = importlib.util.spec_from_file_location("pinned_upstream_ovo_score", source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    scorer = upstream.OVOBenchOfflineScore(None, bundle)
    _, backward = scorer.calculate_score_backward_realtime(bundle["backward"])
    _, realtime = scorer.calculate_score_backward_realtime(bundle["realtime"])
    _, forward = scorer.calculate_score_forward(bundle["forward"])
    ours = protocol.score_complete(population, values)
    for task, scores in (backward | realtime | forward).items():
        assert ours["per_task"][task]["decisions"] == len(scores)
        assert ours["per_task"][task]["correct"] == sum(scores)
    assert original == before
    assert [item["realtime"] for item in bundle["forward"][0]["test_info"]] == [.2, .8]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "unknown", "gold", "choice"])
def test_no_missing_extra_duplicate_or_pre_scored_prediction_is_accepted(fault):
    population = protocol.OVOProtocol().expand_rows(rows())
    values = predictions(population)
    if fault == "missing":
        values.pop()
    elif fault == "duplicate":
        values.append(values[0])
    elif fault == "unknown":
        values[0] = {"decision_id": "unknown", "response": "A"}
    else:
        values[0][fault] = 0
    with pytest.raises(ValueError):
        protocol.score_complete(population, values)


def test_official_ceil_clock_is_explicit_and_never_silently_relabeled_as_strict_annotation_time():
    population = protocol.OVOProtocol().expand_rows(rows())
    decision = population.decisions[0]
    plan = protocol.clip_plan(population, source_root="/private/source", clip_root="/private/clips")
    assert decision.annotation_time == 1.2 and decision.requested_clip_end == 2
    assert plan[0]["requested_end_seconds"] == 2 and plan[0]["annotation_time_seconds"] == 1.2
    record = protocol.inference_record(decision, qualified_observation_end=2.)
    assert record == {"question": decision.prompt, "answer_text": "unused", "query_time": 2.}
    assert decision.annotation_time == 1.2 and "options" not in record and "gt" not in record
    with pytest.raises(ValueError):
        protocol.inference_record(decision, qualified_observation_end=2.01)


def test_zero_end_is_held_and_no_wrong_revision_or_duplicate_parent_is_accepted(tmp_path):
    adapter = protocol.OVOProtocol()
    original = rows()
    original[0]["realtime"] = 0.
    population = adapter.expand_rows(original)
    assert population.statistics["zero_requested_clip_ends"] == 1
    with pytest.raises(ValueError):
        protocol.inference_record(population.decisions[0], qualified_observation_end=0.)
    changed = tmp_path / "wrong.json"
    changed.write_text("[]")
    with pytest.raises(ValueError, match="pinned released population"):
        adapter.load_pinned_population(changed)
    with pytest.raises(ValueError, match="duplicate"):
        adapter.expand_rows(rows() + [rows()[0]])
