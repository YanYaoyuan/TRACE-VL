"""CPU-only StreamingBench protocol preparation, never a model runner.

Official prompt constants and SQA context fragments are read as data from
authenticated pinned MIT upstream source. Nothing imports/executes upstream
code, decodes media, invokes a model, downloads data, or reads TRAIN assets.
Current-answer labels cross only the scoring boundary. The official PO target
output is deliberately an input condition; its target time is controller-only.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

COMMIT = "89299232c4cc1cc3721951173c5f107b48cf6877"
DATASET_REVISION_REFERENCE = "48872fa707124474ce4c5172ddc58efb8bc88058"
TRACKS = ("real", "omni", "sqa", "proactive")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def timestamp_seconds(value):
    """Match upstream integer h:m:s arithmetic; never guess fractional times."""
    if not isinstance(value, str) or not re.fullmatch(r"\d+(?::\d+){0,2}", value):
        raise ValueError("integer canonical timestamp required")
    return sum(int(part) * 60 ** index for index, part in enumerate(reversed(value.split(":"))))


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    setting: str
    reset_model_state: bool = True
    end_exclusive: bool = True


def observation_window(time_stamp, setting):
    query = timestamp_seconds(time_stamp)
    if setting == "main60":
        return Window(max(0, query - 60), query, setting)
    if setting == "full":
        return Window(0, query, setting)
    raise ValueError("choose main60 or full explicitly; the upstream shell default is full")


@dataclass(frozen=True, order=True)
class Locator:
    """Stable canonical nesting ordinals, independent of labels/predictions."""
    group: int
    subset: int
    question: int


@dataclass(frozen=True)
class PublicQuestion:
    video_path: str
    time_stamp: str
    question: str
    options: tuple[str, ...]
    task_type: str


@dataclass(frozen=True)
class Request:
    locator: Locator
    question: PublicQuestion
    window: Window
    prompt: str
    protocol: str
    previous_gold_entries: int = 0

    def proof(self):
        """No raw question/options/answers/video IDs in the portable proof."""
        return {"locator": asdict(self.locator), "window": asdict(self.window),
                "prompt_sha256": hashlib.sha256(self.prompt.encode()).hexdigest(),
                "task_type": self.question.task_type, "protocol": self.protocol,
                "previous_gold_entries": self.previous_gold_entries,
                "current_gold_used": False, "future_gold_used": False}


def public_question(subset, question):
    """Whitelist input fields: answer/ground_truth_time_stamp never copied."""
    options = question.get("options", ())
    if not isinstance(options, (list, tuple)) or len(options) not in (0, 4):
        raise ValueError("canonical four-option or explicit free-response schema required")
    values = (subset.get("video_path"), question.get("time_stamp"), question.get("question"),
              question.get("task_type"))
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError("canonical public metadata fields are missing")
    if any(not isinstance(option, str) for option in options):
        raise ValueError("canonical option strings required")
    timestamp_seconds(values[1])
    return PublicQuestion(values[0], values[1], values[2], tuple(options), values[3])


def normalized_options(options):
    """Exact pinned behavior: prefix all four only when the first lacks A."""
    if len(options) != 4:
        raise ValueError("four options required")
    return tuple(options) if options[0].startswith("A.") else tuple(
        f"{chr(65 + index)}. {option}" for index, option in enumerate(options))


def _safe_fragment(node, values):
    """Restricted AST f-string data renderer; no eval, calls or attribute access."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int)):
        return node.value
    if isinstance(node, ast.Name) and node.id in values:
        return values[node.id]
    if isinstance(node, ast.Subscript):
        parent = _safe_fragment(node.value, values)
        key = _safe_fragment(node.slice, values)
        if isinstance(parent, Mapping) and key in parent:
            return parent[key]
        if isinstance(parent, (tuple, list)) and type(key) is int and 0 <= key < len(parent):
            return parent[key]
        raise ValueError("unexpected upstream f-string subscript")
    if isinstance(node, ast.JoinedStr):
        fragments = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                fragments.append(value.value)
            elif isinstance(value, ast.FormattedValue) and value.conversion == -1 and value.format_spec is None:
                fragments.append(str(_safe_fragment(value.value, values)))
            else:
                raise ValueError("unreviewed upstream f-string formatting")
        return "".join(fragments)
    raise ValueError("upstream prompt AST exceeds the reviewed data-only contract")


class UpstreamContract:
    def __init__(self, directory=None):
        directory = Path(__file__).parent if directory is None else Path(directory)
        pins = json.loads((directory / "source-pins.json").read_text())
        if pins["commit"] != COMMIT or not pins["all_fetched_blobs_verified"]:
            raise ValueError("upstream source revision differs")
        self.modules = {}
        for name, entry in pins["files"].items():
            raw = (directory / "upstream" / name).read_bytes()
            blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            if blob != entry["git_blob_sha1"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError("authenticated upstream source changed")
            if name.endswith(".py"):
                self.modules[name] = ast.parse(raw.decode(), filename=name)
        self.pins = pins

    def constant(self, module, name):
        found = [ast.literal_eval(node.value) for node in self.modules[module].body
                 if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name
                                                        for target in node.targets)]
        if len(found) != 1 or not isinstance(found[0], str):
            raise ValueError("unique upstream literal prompt constant unavailable")
        return found[0]

    def mc_prompt(self, question):
        module = "src/benchmark/StreamingBench.py"
        if question.options:
            return self.constant(module, "PROMPT_TEMPLATE").format(
                question.question, *normalized_options(question.options)) + "\n\nThe best option is:"
        return self.constant(module, "PROMPT_TEMPLATE_WITHOUT_OPTIONS").format(question.question) + "\n\nAnswer:"

    def sqa_context(self, previous):
        """Render only explicitly PREVIOUS QA entries, including previous gold."""
        module = self.modules["src/benchmark/StreamingBenchSQA.py"]
        augments = [node.value for node in ast.walk(module) if isinstance(node, ast.AugAssign)
                    and isinstance(node.target, ast.Name) and node.target.id == "context"]
        prefixes = [node.value for node in augments if isinstance(node, ast.Constant) and isinstance(node.value, str)]
        fragments = [node for node in augments if isinstance(node, ast.JoinedStr)]
        if len(prefixes) != 1 or len(fragments) != 1:
            raise ValueError("upstream SQA context schema changed")
        result = prefixes[0] if previous else ""
        for question, gold in previous:
            if gold not in ("A", "B", "C", "D"):
                raise ValueError("previous SQA gold must be its canonical option letter")
            result += _safe_fragment(fragments[0], {
                "question": {"time_stamp": question.time_stamp, "answer": gold},
                "ques": question.question, "options": normalized_options(question.options)})
        return result

    def sqa_prompt(self, question, previous):
        return self.constant("src/benchmark/StreamingBenchSQA.py", "PROMPT_TEMPLATE").format(
            self.sqa_context(previous), question.question, *normalized_options(question.options))

    def proactive_prompt(self, question, *, target_output=None):
        module = "src/benchmark/StreamingBenchProactive.py"
        text = question
        if target_output is not None:
            if not isinstance(target_output, str) or not target_output:
                raise ValueError("official PO target-output condition required")
            assignments = [node.value for node in ast.walk(self.modules[module]) if isinstance(node, ast.Assign)
                           and any(isinstance(target, ast.Name) and target.id == "query" for target in node.targets)]
            if len(assignments) != 1:
                raise ValueError("upstream PO condition schema changed")
            text = _safe_fragment(assignments[0], {"question": {
                "question": question, "ground_truth_output": target_output}})
        return self.constant(module, "PROMPT_TEMPLATE_PROACTIVE").format(text)


def canonical_entries(data, track):
    if track not in TRACKS or not isinstance(data, list):
        raise ValueError("pinned canonical track JSON list required")
    for group_index, group in enumerate(data):
        subsets = group if track == "sqa" else [group]
        if not isinstance(subsets, list):
            raise ValueError("SQA requires nested video-group/subset lists")
        for subset_index, subset in enumerate(subsets):
            if not isinstance(subset, dict) or not isinstance(subset.get("questions"), list):
                raise ValueError("canonical subset/questions schema differs")
            for question_index, question in enumerate(subset["questions"]):
                if not isinstance(question, dict):
                    raise ValueError("canonical question objects required")
                yield Locator(group_index, subset_index, question_index), subset, question


def mc_request(contract, data, locator, track, setting):
    if track not in ("real", "omni"):
        raise ValueError("use the separate SQA and PO request contracts")
    matches = [(subset, question) for key, subset, question in canonical_entries(data, track) if key == locator]
    if len(matches) != 1:
        raise ValueError("canonical question locator is absent")
    question = public_question(*matches[0])
    return Request(locator, question, observation_window(question.time_stamp, setting),
                   contract.mc_prompt(question), "pinned-independent-window-mc-v1")


def sqa_request(contract, data, locator, setting):
    """Reconstruct gold history on every call, including resumed/skipped rows.

    No response/model-state ledger is used as textual context. Canonical nesting
    order is preserved; future/current answer fields are never read here.
    """
    previous = []
    for key, subset, private in canonical_entries(data, "sqa"):
        if key.group != locator.group:
            continue
        question = public_question(subset, private)
        if key == locator:
            now = timestamp_seconds(question.time_stamp)
            if any(old.video_path != question.video_path or timestamp_seconds(old.time_stamp) > now
                   for old, _gold in previous):
                raise ValueError("SQA group source/order requires qualification; never reorder or admit future gold")
            return Request(locator, question, observation_window(question.time_stamp, setting),
                contract.sqa_prompt(question, previous), "pinned-sqa-previous-gold-reconstructed-v1", len(previous))
        if key < locator:
            previous.append((question, private["answer"]))
    raise ValueError("canonical SQA locator is absent")


def proactive_poll_times(start_time_stamp, private_ground_truth_time_stamp):
    """Controller-only finite horizon; never pass ground-truth time to the LM."""
    start, gold = timestamp_seconds(start_time_stamp), timestamp_seconds(private_ground_truth_time_stamp)
    if gold < start:
        raise ValueError("PO target time precedes its condition start")
    return tuple(range(start + 1, gold + 5))


def proactive_window(start_time_stamp, current_time):
    start = timestamp_seconds(start_time_stamp)
    if type(current_time) is not int or current_time <= start:
        raise ValueError("PO requests must follow the condition start")
    # The pinned PO loop ignores context_time; do not replace with main60/full.
    return Window(start, current_time, "pinned-po-start-to-poll", reset_model_state=True)


def proactive_should_emit(response):
    if not isinstance(response, str):
        raise ValueError("raw PO string required")
    return "yes" in response.strip().lower()


def score_mc_raw(response, private_gold):
    if not isinstance(response, str) or private_gold not in ("A", "B", "C", "D"):
        raise ValueError("raw decoded response and canonical gold option required")
    return {"upstream_first_character_correct": response[0] == private_gold if response else None,
            "upstream_score_defined": bool(response),
            "raw_nonempty": bool(response), "exact_single_letter_format": bool(re.fullmatch(r"[A-D]", response)),
            "scope": "nonempty first-character upstream metric; empty real/omni raises upstream and SQA skips; no silent denominator change"}


def score_proactive_raw(result, *, private_ground_truth_time_stamp, private_ground_truth_output):
    """Reproduce pinned last-assistant time and case-sensitive substring rule."""
    if not isinstance(result, dict) or not isinstance(result.get("dialog_history"), list):
        raise ValueError("complete PO dialog-history result required")
    history = result["dialog_history"]
    if not history or not isinstance(history[-1], dict) or history[-1].get("role") != "assistant":
        raise ValueError("PO history must end in an actual assistant response")
    last = history[-1]
    if (type(last.get("time")) not in (int, float) or not math.isfinite(last["time"])
            or not isinstance(last.get("content"), str) or not isinstance(private_ground_truth_output, str)):
        raise ValueError("invalid PO scoring fields")
    time_correct = abs(last["time"] - timestamp_seconds(private_ground_truth_time_stamp)) <= 2
    return {"time_correct": time_correct,
            "answer_correct": time_correct and private_ground_truth_output in last["content"],
            "scope": "pinned last history entry rule, not answer-only accuracy or unrestricted proactive triggering"}


def completion_gate(expected: Sequence[Locator], predictions):
    """Refuse missing/duplicate/extra rows BEFORE any correctness aggregation."""
    expected = tuple(expected)
    if len(expected) != len(set(expected)):
        raise ValueError("expected canonical locators are duplicated")
    found = [prediction["locator"] for prediction in predictions]
    if any(not isinstance(value, Locator) for value in found):
        raise ValueError("prediction locators must retain the canonical nesting")
    if len(found) != len(set(found)) or len(found) != len(expected) or set(found) != set(expected):
        raise ValueError("incomplete or mismatched full-cohort predictions; no score permitted")
    return {"complete": True, "questions": len(expected), "ordered_locators_sha256": digest([asdict(x) for x in expected])}


def mc_scoring_gate(expected, predictions):
    """A full-count official-counter invocation requires every raw string nonempty.

    Empty real/omni output causes an upstream response[0] IndexError; SQA omits
    it. Neither behavior licenses quietly replacing the full denominator.
    A separately named all-row failure-inclusive companion may count empties
    wrong, but this strict official-compatible gate does not do that.
    """
    proof = completion_gate(expected, predictions)
    if any(not isinstance(prediction.get("response"), str) or not prediction["response"]
           for prediction in predictions):
        raise ValueError("empty/missing/nonstring MC output: official full-count score held")
    return {**proof, "all_raw_responses_nonempty": True}
