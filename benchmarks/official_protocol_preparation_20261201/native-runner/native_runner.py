"""Thin, unadmitted native-model runner contracts; stdlib import surface.

It accepts an exact public prompt and a separately qualified clip. It is not a
media producer, benchmark orchestrator, scorer, or new model implementation.
Actual Torch/model imports are isolated in executed_runtime.py. No work starts
on import. Only explicit engineering execution is currently supported.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

POLICY = "official-prompt-qualified-clip-native-cap128-v1"
RELEASE_ID = "9413fbae7eb67a9a76ba33e20e33fa84f5b4d1323c20db6a490f28d854e84d28"
PLACEHOLDER = "unused"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def require_sha(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("an explicit lowercase SHA256 digest is required")
    return value


@dataclass(frozen=True)
class PublicRequest:
    request_id: str
    prompt: str
    qualified_clip: str
    role: str = "short"

    @classmethod
    def from_mapping(cls, value):
        # A caller must construct this public boundary explicitly; do not pass
        # entire benchmark annotation objects and silently discard their gold.
        if not isinstance(value, dict) or set(value) != {"request_id", "prompt", "qualified_clip", "role"}:
            raise ValueError("request must contain exactly public prompt/clip/role/identifier fields")
        result = cls(**value)
        if (any(not isinstance(item, str) or not item for item in
                (result.request_id, result.prompt, result.qualified_clip))
                or result.role not in ("short", "free")):
            raise ValueError("invalid public request fields")
        return result


@dataclass(frozen=True)
class RunnerConfig:
    runtime_source: str
    model: str
    checkpoint: str
    common_full_checkpoint: str
    subject: str
    feature_cache: str
    media_producer_sha256: str
    device: str = "cuda:0"
    short_max_new_tokens: int = 8
    free_max_new_tokens: int = 64
    engineering_only: bool = True

    def validate(self):
        if self.subject not in ("initial_full", "none", "unnormalized", "conserved"):
            raise ValueError("only the executed current native F/checkpoint architectures are supported")
        if self.engineering_only is not True:
            raise ValueError("this source has no actual-GPU runner admission yet; full evaluation is not enabled")
        if any(type(value) is not int or not 1 <= value <= 256
               for value in (self.short_max_new_tokens, self.free_max_new_tokens)):
            raise ValueError("freeze finite positive raw-greedy budgets, at most256 tokens")
        require_sha(self.media_producer_sha256)


@dataclass(frozen=True)
class QualifiedClip:
    path: str
    clip_sha256: str
    metadata_path: str
    metadata_sha256: str
    qualification_path: str
    qualification_sha256: str
    source_sha256: str
    source_offset_seconds: float
    query_source_seconds: float
    clip_duration_seconds: float
    clip_policy: str
    descriptor_sha256: str

    @property
    def query_clip_seconds(self):
        # Decimal JSON clocks avoid an offset subtraction moving an exact
        # half-open boundary by one binary floating-point rounding step.
        return float(Fraction(str(self.query_source_seconds)) - Fraction(str(self.source_offset_seconds)))


def load_qualified_clip(descriptor_path, expected_producer):
    """Authenticate already-produced media/metadata; never produce or repair it.

    The offset maps normalized first-frame time0 to the ORIGINAL source clock.
    query_source is the declared visible cutoff, not a hidden scoring timestamp.
    OVO ceil and StreamingBench window policies remain separately named.
    """
    descriptor_path = Path(descriptor_path).resolve()
    raw = descriptor_path.read_bytes()
    value = json.loads(raw)
    required = {"schema", "path", "clip_sha256", "metadata_path", "metadata_sha256",
                "qualification_path", "qualification_sha256"}
    if not isinstance(value, dict) or set(value) != required or value["schema"] != "qualified-native-clip-v1":
        raise ValueError("a separate qualified-native-clip-v1 descriptor is required")
    paths = {}
    for field in ("path", "metadata_path", "qualification_path"):
        if not isinstance(value[field], str) or not value[field]:
            raise ValueError("qualified artifact path is missing")
        path = Path(value[field])
        paths[field] = str((descriptor_path.parent / path).resolve())
    for field, checksum in (("path", "clip_sha256"), ("metadata_path", "metadata_sha256"),
                            ("qualification_path", "qualification_sha256")):
        if file_sha(paths[field]) != require_sha(value[checksum]):
            raise ValueError("qualified clip/metadata/receipt bytes changed")
    receipt = json.loads(Path(paths["qualification_path"]).read_text())
    if (receipt.get("schema") != "qualified-native-clip-receipt-v1"
            or receipt.get("complete") is not True or receipt.get("passed") is not True
            or receipt.get("producer_sha256") != require_sha(expected_producer)
            or receipt.get("clip_sha256") != value["clip_sha256"]
            or receipt.get("metadata_sha256") != value["metadata_sha256"]
            or receipt.get("end_exclusive") is not True
            or receipt.get("pts_strictly_increasing") is not True or receipt.get("decode_verified") is not True):
        raise ValueError("clip qualification is incomplete or uses another producer/policy")
    require_sha(receipt.get("source_sha256"))
    numbers = [receipt.get(field) for field in
               ("source_offset_seconds", "query_source_seconds", "clip_duration_seconds")]
    if (any(type(item) not in (int, float) or not math.isfinite(item) for item in numbers)
            or not 0 <= numbers[0] < numbers[1] or numbers[2] <= 0
            or Fraction(str(numbers[1])) - Fraction(str(numbers[0])) > Fraction(str(numbers[2]))
            or not isinstance(receipt.get("clip_policy"), str) or not receipt["clip_policy"]):
        raise ValueError("qualified source/clip clock mapping is inconsistent")
    clip = QualifiedClip(**paths, clip_sha256=value["clip_sha256"], metadata_sha256=value["metadata_sha256"],
        qualification_sha256=value["qualification_sha256"], source_sha256=receipt["source_sha256"],
        source_offset_seconds=float(numbers[0]), query_source_seconds=float(numbers[1]),
        clip_duration_seconds=float(numbers[2]), clip_policy=receipt["clip_policy"],
        descriptor_sha256=hashlib.sha256(raw).hexdigest())
    metadata = json.loads(Path(clip.metadata_path).read_text())
    return clip, metadata


def sampling_plan(clip, metadata):
    frames = metadata.get("frames") if isinstance(metadata, dict) else None
    streams = metadata.get("streams") if isinstance(metadata, dict) else None
    if not isinstance(frames, list) or not frames or not isinstance(streams, list) or not streams:
        raise ValueError("qualified full video metadata is missing")
    try:
        pts = [float(frame["best_effort_timestamp_time"]) for frame in frames]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("qualified finite PTS are required") from error
    if any(not math.isfinite(value) for value in pts) or any(a >= b for a, b in zip(pts, pts[1:])):
        raise ValueError("no dropping/reordering of bad or repeated PTS is permitted")
    normalized = [value - pts[0] for value in pts]
    if normalized[-1] >= clip.clip_duration_seconds:
        raise ValueError("qualified clip duration does not bound its actual frame timestamps")
    exact_pts = [Fraction(str(frame["best_effort_timestamp_time"])) for frame in frames]
    query_exact = Fraction(str(clip.query_source_seconds)) - Fraction(str(clip.source_offset_seconds))
    eligible = tuple(index for index, time in enumerate(exact_pts) if 0 <= time - exact_pts[0] < query_exact)
    blocks = min(64, len(eligible) // 2)
    if blocks < 2:
        raise ValueError("held: fewer than4 actual causal frames; no repeated-frame warmup is implemented")
    return {"steps": blocks, "frames": 2 * blocks, "eligible_frames": len(eligible),
            "eligible_indices": eligible, "normalized_pts": tuple(normalized),
            "query_clip_seconds": clip.query_clip_seconds,
            # The frozen decoder is inclusive. Ending at the LAST admitted PTS
            # reproduces precisely the qualified half-open eligible frame set,
            # including when float PTS normalization rounds a boundary slightly.
            "decode_end_inclusive_seconds": normalized[eligible[-1]],
            "source_offset_seconds": clip.source_offset_seconds,
            "query_source_seconds": clip.query_source_seconds, "clock": "native-clip-relative",
            "end_exclusive": True, "sampling": "frozen uniform-frame-index-within-observation-v1"}


def free_text_record(request, clip, plan):
    """Exactly the official prompt; placeholder only satisfies the frozen API.

    No options key means question_and_answer does NOT add the internal MC
    instruction. generate_native never embeds or scores the constant placeholder.
    """
    return {"id": digest([POLICY, request.request_id, request.prompt, clip.descriptor_sha256]),
            "video": clip.path, "protocol": "online", "question": request.prompt,
            "answer_text": PLACEHOLDER, "query_time": plan["query_clip_seconds"],
            "observation": {"start": 0., "end": plan["decode_end_inclusive_seconds"]}}


def cache_binding(request, clip, plan, visual_producer):
    # Independent of LoRA/calibration: vision is frozen. The exact official
    # prompt/layout still binds its entry, preventing an old-MC-prompt collision.
    return {"policy": POLICY, "clip_sha256": clip.clip_sha256, "metadata_sha256": clip.metadata_sha256,
            "qualification_sha256": clip.qualification_sha256, "source_sha256": clip.source_sha256,
            "source_offset_seconds": clip.source_offset_seconds, "query_source_seconds": clip.query_source_seconds,
            "clip_policy": clip.clip_policy, "prompt_sha256": hashlib.sha256(request.prompt.encode()).hexdigest(),
            "steps": plan["steps"], "pixels": 65536, "timestamp_policy": "native-index-fps",
            "visual_producer": visual_producer}


def validate_frame_audit(audit, clip, plan):
    indices = audit["frame_indices"]
    times = [float(value) for pair in audit["frame_times"] for value in pair]
    if (len(indices) != plan["frames"] or len(times) != len(indices) or len(set(indices)) != len(indices)
            or any(type(index) is not int or index not in plan["eligible_indices"] for index in indices)
            or any(a >= b for a, b in zip(indices, indices[1:]))
            or any(time != plan["normalized_pts"][index] for index, time in zip(indices, times))
            or any(not 0 <= time < clip.query_clip_seconds for time in times)
            or audit["video_sha256"] != clip.clip_sha256):
        raise ValueError("cached/native observation differs from the qualified causal clip")
    return indices, times


def validate_observation(record, request, clip, plan):
    layout = record["native_layout"]
    audit = layout.audit
    if (record.get("question") != request.prompt or layout.question != request.prompt
            or record.get("answer_text") != PLACEHOLDER or "options" in record
            or any(name in record for name in ("answer", "gold", "label", "ground_truth", "correct"))
            or record["query_time"] != plan["query_clip_seconds"]):
        raise ValueError("official prompt/gold-free native record changed")
    indices, times = validate_frame_audit(audit, clip, plan)
    return {"clip_sha256": clip.clip_sha256, "source_sha256": clip.source_sha256,
            "descriptor_sha256": clip.descriptor_sha256, "qualification_sha256": clip.qualification_sha256,
            "metadata_sha256": clip.metadata_sha256, "clip_policy": clip.clip_policy,
            "source_offset_seconds": clip.source_offset_seconds, "query_source_seconds": clip.query_source_seconds,
            "native_query_clip_seconds": clip.query_clip_seconds, "native_clock": "clip-relative",
            "frame_count": len(indices), "frame_indices_sha256": digest(indices),
            "native_frame_times_sha256": digest(audit["frame_times"]),
            "first_source_frame_time": times[0] + clip.source_offset_seconds,
            "last_source_frame_time": times[-1] + clip.source_offset_seconds,
            "decoded_rgb_sha256": audit["decoded_rgb_sha256"], "native_input_ids_sha256": audit["input_ids_sha256"],
            "prompt_sha256": hashlib.sha256(request.prompt.encode()).hexdigest(), "no_future_frames": True}


class NativeRunner:
    """Compose authenticated executed factories; no LM/cache state retained here."""
    def __init__(self, config, runtime):
        config.validate()
        self.config, self.runtime = config, runtime

    def generate(self, request):
        if not isinstance(request, PublicRequest):
            raise ValueError("construct an explicit PublicRequest, never a private annotation mapping")
        # Validate even when the request was constructed directly as a dataclass.
        PublicRequest.from_mapping(asdict(request))
        clip, metadata = load_qualified_clip(request.qualified_clip, self.config.media_producer_sha256)
        plan = sampling_plan(clip, metadata)
        record = free_text_record(request, clip, plan)
        binding = cache_binding(request, clip, plan, self.runtime.visual_producer)
        namespace = Path(self.config.feature_cache) / POLICY / digest(binding)
        steps, record, cache_proof = self.runtime.sample(record, clip, metadata, plan, namespace)
        if len(steps) != plan["steps"]:
            raise ValueError("native visual block count changed")
        observation = validate_observation(record, request, clip, plan)
        budget = self.config.short_max_new_tokens if request.role == "short" else self.config.free_max_new_tokens
        result, architecture = self.runtime.generate_native(steps, record, budget)
        required = {"token_ids", "response", "eos", "truncated", "stop_reason", "stop_token_id",
                    "predicted_tokens", "max_new_tokens"}
        if (not isinstance(result, dict) or not required.issubset(result)
                or not isinstance(result["response"], str) or result["max_new_tokens"] != budget
                or not isinstance(result["token_ids"], list) or len(result["token_ids"]) > budget
                or any(type(token) is not int or token < 0 for token in result["token_ids"])
                or any(key in result for key in ("choice", "correct", "gold", "option_logits", "gold_option_nll"))):
            raise ValueError("raw executed generation result contract changed")
        return {"request_id": request.request_id, "raw_response": result["response"], "generation": result,
                "observation": observation, "architecture": architecture,
                "checkpoint_runtime": self.runtime.proof, "feature_cache": {"namespace": str(namespace),
                    "binding_sha256": digest(binding), **cache_proof},
                "generation_policy": {"role": request.role, "max_new_tokens": budget,
                    "full_vocabulary_greedy": True, "forced_options": False, "response_cleanup": False},
                "cache_lifecycle": "executed factory creates a fresh disposable native cache on every call",
                "engineering_only": True, "actual_runner_GPU_admitted": False, "official_ready": False}

    def close(self):
        self.runtime.close()


def authenticate_source(source, pins):
    source = Path(source).resolve()
    if pins.get("release_id") != RELEASE_ID:
        raise ValueError("executed source release differs")
    for name, expected in pins["source_files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or file_sha(source / relative) != expected:
            raise ValueError("executed runtime source changed")
    return {"release_id": RELEASE_ID, "source_files": len(pins["source_files"]),
            "source_files_sha256": digest(pins["source_files"])}


def require_preimport_environment():
    if os.environ.get("USE_HUB_KERNELS") != "NO":
        raise ValueError("set USE_HUB_KERNELS=NO before Python imports; only admitted Torch policy is supported")
