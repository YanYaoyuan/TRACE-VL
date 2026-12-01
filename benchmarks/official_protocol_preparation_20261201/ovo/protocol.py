"""Source-only OVO offline protocol adapter: stdlib, no media/model execution.

The released pinned population is 1,640 parents / 3,035 scored decisions.
This module does not qualify clips, run a VLM, or certify an official result.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

REVISION = "c34093f9a072d93f9e1c6b923446dfba71f4528e"
ANNOTATION_BLOB = "72a84caa67e077f381434bbc811fc96b445c51be"
ANNOTATION_SHA256 = "dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97"
UPSTREAM_BLOBS = {
    "constant.py": "b9a03ca03b7e94a93b6fc8173e5b20a9638dbfc1",
    "utils/OVOBench.py": "958b5a60edf3af4b4bc709a312ef605faa85f2b3",
    "utils/OVOBenchScore.py": "bc40620f343c27d7880c5831d4587b6c4c84c1ba",
    "utils/chunk_videos.py": "afbded63f016b8aa63c3cc550f27594e27837cda",
}
BACKWARD = ("EPM", "ASI", "HLD")
REALTIME = ("OCR", "ACR", "ATR", "STU", "FPD", "OJR")
FORWARD = ("REC", "SSR", "CRR")
CATEGORIES = {"backward": BACKWARD, "realtime": REALTIME, "forward": FORWARD}
RELEASED_COUNTS = {"parents": 1640, "sources": 644, "mc_decisions": 1468,
                   "far_parents": 172, "far_decisions": 1567, "decisions": 3035}
RECORD_COUNTS = {"ACR": 109, "ASI": 148, "ATR": 116, "CRR": 48, "EPM": 297,
                 "FPD": 101, "HLD": 186, "OCR": 149, "OJR": 184, "REC": 82,
                 "SSR": 42, "STU": 178}


def git_blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Decision:
    """Only permitted model inputs and source addresses; no gold label."""
    decision_id: str
    parent_index: int
    parent_id: str
    poll_index: int | None
    task: str
    category: str
    video: str
    annotation_time: float
    prompt: str

    @property
    def clip_filename(self):
        suffix = "" if self.poll_index is None else "_" + str(self.poll_index)
        return self.parent_id + suffix + ".mp4"

    @property
    def requested_clip_end(self):
        return math.ceil(self.annotation_time)


@dataclass(frozen=True)
class Population:
    decisions: tuple[Decision, ...]
    private_gold: object
    private_original_rows: tuple
    statistics: object
    annotation_sha256: str | None


class OVOProtocol:
    def __init__(self, upstream=None):
        root = Path(upstream) if upstream is not None else Path(__file__).with_name("upstream")
        for name, expected in UPSTREAM_BLOBS.items():
            if git_blob((root / name).read_bytes()) != expected:
                raise ValueError("pinned official OVO source differs: " + name)
        names = {"BR_PROMPT_TEMPLATE", "REC_PROMPT_TEMPLATE", "SSR_PROMPT_TEMPLATE", "CRR_PROMPT_TEMPLATE"}
        values = {}
        for node in ast.parse((root / "constant.py").read_text()).body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in names:
                        if target.id in values:
                            raise ValueError("ambiguous official prompt constant")
                        values[target.id] = ast.literal_eval(node.value)
        if values.keys() != names or any(not isinstance(value, str) for value in values.values()):
            raise ValueError("official prompt constants are incomplete")
        self.templates = MappingProxyType(values)

    def load_pinned_population(self, path):
        raw = Path(path).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != ANNOTATION_SHA256 or git_blob(raw) != ANNOTATION_BLOB:
            raise ValueError("official annotation differs from the pinned released population")
        population = self.expand_rows(json.loads(raw), annotation_sha256=sha)
        if (dict(population.statistics["counts"]) != RELEASED_COUNTS
                or dict(population.statistics["parents_per_task"]) != RECORD_COUNTS):
            raise ValueError("pinned population counts differ; do not drop or invent decisions")
        return population

    def expand_rows(self, rows, *, annotation_sha256=None):
        """Pure schema adapter; fixtures may be partial, official loader may not."""
        if not isinstance(rows, list) or not rows:
            raise ValueError("OVO annotation must be a nonempty list")
        decisions, labels, ids, filenames, sources = [], {}, set(), set(), set()
        parents_per_task, decisions_per_task = Counter(), Counter()
        for parent_index, row in enumerate(rows):
            parent_id, task, video = str(row["id"]), row["task"], row["video"]
            if (not re.fullmatch(r"[A-Za-z0-9_-]+", parent_id) or parent_id in ids
                    or task not in (*BACKWARD, *REALTIME, *FORWARD)
                    or not isinstance(video, str) or not video or "\\" in video
                    or PurePosixPath(video).is_absolute() or ".." in PurePosixPath(video).parts):
                raise ValueError("invalid/duplicate official parent or source address")
            ids.add(parent_id)
            sources.add(video)
            parents_per_task[task] += 1
            category = next(name for name, tasks in CATEGORIES.items() if task in tasks)
            if task not in FORWARD:
                options, gt = row["options"], row["gt"]
                if (not isinstance(row["question"], str) or not row["question"].strip()
                        or not isinstance(options, list) or not 2 <= len(options) <= 26
                        or any(not isinstance(option, str) or not option.strip() for option in options)
                        or type(gt) is not int or not 0 <= gt < len(options)):
                    raise ValueError("invalid official MC fields")
                formatted = "; ".join(f"{chr(65 + i)}. {option}" for i, option in enumerate(options)) + ";"
                prompts = [(None, row["realtime"], self.templates["BR_PROMPT_TEMPLATE"].format(
                    row["question"], formatted), chr(65 + gt))]
            else:
                polls = row["test_info"]
                if not isinstance(polls, list) or not polls:
                    raise ValueError("FAR requires every original test_info decision")
                prompts = []
                for index, poll in enumerate(polls):
                    if task == "REC":
                        prompt = self.templates["REC_PROMPT_TEMPLATE"].format("How many times did they " + row["activity"] + "?")
                        gold = poll["count"]
                    elif task == "SSR":
                        prompt = self.templates["SSR_PROMPT_TEMPLATE"].format(poll["step"])
                        gold = poll["type"]
                    else:
                        prompt = self.templates["CRR_PROMPT_TEMPLATE"].format(row["question"])
                        gold = poll["type"]
                    prompts.append((index, poll["realtime"], prompt, gold))
            for index, realtime, prompt, gold in prompts:
                if type(realtime) not in (int, float) or not math.isfinite(realtime) or realtime < 0:
                    raise ValueError("invalid official source query time")
                key = digest([parent_index, parent_id, task, index])
                decision = Decision(key, parent_index, parent_id, index, task, category, video, float(realtime), prompt)
                if key in labels or decision.clip_filename in filenames:
                    raise ValueError("duplicate expanded decision/official clip name")
                filenames.add(decision.clip_filename)
                decisions.append(decision)
                labels[key] = gold
                decisions_per_task[task] += 1
        counts = {"parents": len(rows), "sources": len(sources),
                  "mc_decisions": sum(decisions_per_task[task] for task in (*BACKWARD, *REALTIME)),
                  "far_parents": sum(parents_per_task[task] for task in FORWARD),
                  "far_decisions": sum(decisions_per_task[task] for task in FORWARD), "decisions": len(decisions)}
        statistics = {"counts": counts, "parents_per_task": dict(sorted(parents_per_task.items())),
                      "decisions_per_task": dict(sorted(decisions_per_task.items())),
                      "ordered_decision_ids_sha256": digest([item.decision_id for item in decisions]),
                      "zero_requested_clip_ends": sum(item.requested_clip_end == 0 for item in decisions)}
        return Population(tuple(decisions), MappingProxyType(labels), tuple(copy.deepcopy(rows)),
                          MappingProxyType(statistics), annotation_sha256)


def inference_record(decision, *, qualified_observation_end):
    """Free-text native-packing seam; NEVER pass a parent/test_info/gold object.

    The rounded official clip clock is explicit and is NOT strict causality at
    annotation_time. A real runner must first qualify the clip/decoder/PTS and
    keep the unchanged annotation target time in its separate observation audit.
    """
    end = qualified_observation_end
    if (type(end) not in (int, float) or not math.isfinite(end)
            or not 0 < end <= decision.requested_clip_end):
        raise ValueError("qualified official clip end is unavailable or exceeds the declared ceil bound")
    return {"question": decision.prompt, "answer_text": "unused", "query_time": float(end)}


def clip_plan(population, *, source_root, clip_root):
    """CPU-only REQUESTS, not qualified media or commands to execute upstream."""
    return [{"decision_id": item.decision_id, "source_path": str(Path(source_root) / item.video),
             "output_path": str(Path(clip_root) / item.clip_filename), "source_start_seconds": 0.,
             "annotation_time_seconds": item.annotation_time,
             "requested_end_seconds": item.requested_clip_end,
             "effective_end_rule": "min(ceil(annotation_time), qualified_source_duration)",
             "status": "UNQUALIFIED; no media was decoded or written"} for item in population.decisions]


def _responses(population, predictions):
    expected = {item.decision_id for item in population.decisions}
    observed = {}
    for item in predictions:
        key, response = item["decision_id"], item["response"]
        if key in observed or key not in expected or (response is not None and not isinstance(response, str)):
            raise ValueError("duplicate/unknown prediction or nonraw response")
        if {"gold", "ground_truth", "label", "choice", "correct"}.intersection(item):
            raise ValueError("raw inference predictions must not contain gold or cached scoring decisions")
        observed[key] = response
    if set(observed) != expected:
        raise ValueError("all original decisions are required; null responses stay in the denominator")
    return observed


def exact_raw_score(task, response, gold):
    """Literal pinned OVOBenchScore semantics, including permissive parsing."""
    if response is None:
        return 0
    if not isinstance(response, str):
        raise ValueError("raw generated response must be text or null")
    if task in (*BACKWARD, *REALTIME):
        return int(gold in response)
    if task == "REC":
        return int("".join(re.findall(r"\d+", response)) == str(gold))
    if task in ("SSR", "CRR"):
        if (response == "N" and gold == 0) or (response == "Y" and gold == 1):
            return 1
        return int(("No" if gold == 0 else "Yes") in response)
    raise ValueError("unknown official OVO task")


def score_complete(population, predictions):
    responses = _responses(population, predictions)
    values = {task: [] for task in (*BACKWARD, *REALTIME, *FORWARD)}
    for item in population.decisions:
        values[item.task].append(exact_raw_score(item.task, responses[item.decision_id], population.private_gold[item.decision_id]))
    per_task = {task: {"decisions": len(items), "correct": sum(items), "percent": 100 * sum(items) / len(items)}
                for task, items in values.items() if items}
    macros = {name: (sum(per_task[task]["percent"] for task in tasks) / len(tasks)
                     if all(task in per_task for task in tasks) else None)
              for name, tasks in CATEGORIES.items()}
    return {"questions_or_poll_decisions": len(responses), "null_responses": sum(value is None for value in responses.values()),
            "per_task": per_task, "category_task_macro_percent": macros,
            "official_formula_overall_percent": sum(macros.values()) / 3 if all(value is not None for value in macros.values()) else None,
            "missing_tasks": [task for task, items in values.items() if not items],
            "annotation_sha256": population.annotation_sha256,
            "official_ready": False,
            "scope": "Exact pinned raw-response formula only; media/prompt/model protocol still requires admission"}


def upstream_result_bundle(population, predictions):
    """Private upstream-compatible layout; preserve poll order and input rows."""
    responses = _responses(population, predictions)
    result = {name: [] for name in CATEGORIES}
    forward = {}
    for item in population.decisions:
        row = population.private_original_rows[item.parent_index]
        response = responses[item.decision_id]
        if item.poll_index is None:
            result[item.category].append({key: row[key] for key in ("id", "video", "task", "question")} |
                                         {"response": response, "ground_truth": population.private_gold[item.decision_id]})
        else:
            if item.parent_index not in forward:
                forward[item.parent_index] = copy.deepcopy(row)
                result["forward"].append(forward[item.parent_index])
            forward[item.parent_index]["test_info"][item.poll_index]["response"] = response
    return result
