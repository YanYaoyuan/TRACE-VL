"""Explicit future engineering call only; no queue, media production or scoring."""
import argparse
import json
from pathlib import Path

from executed_runtime import ExecutedRuntime
from native_runner import NativeRunner, PublicRequest, RunnerConfig, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("never overwrite a raw generation artifact")
    config = RunnerConfig(**json.loads(args.config.read_text()))
    config.validate()
    request = PublicRequest.from_mapping(json.loads(args.request.read_text()))
    runner = NativeRunner(config, ExecutedRuntime(config))
    try:
        result = {"complete": True, **runner.generate(request)}
        with args.out.open("x") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        print(json.dumps({"complete": True, "raw_result_sha256": digest(result),
                          "generated_tokens": len(result["generation"]["token_ids"]),
                          "engineering_only": True, "actual_runner_GPU_admitted": False,
                          "official_ready": False}))
    finally:
        runner.close()


if __name__ == "__main__":
    main()
