"""Benchmark exact precompiled input extraction for A/B/C prediction callbacks."""

from __future__ import annotations

from datetime import UTC, datetime
import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zhixun.data import digest, verify_inputs, write_json
from zhixun.fast_input import CompiledInputSchema
from zhixun.prediction_runtime import load_prediction_model
from zhixun.vendor.data import flatten, json_value


CHECKPOINTS = {
    "A": ROOT / "artifacts/a-study-sdk-20261129T084121-5f46/A-docker-sampler/checkpoint.npz",
    "B": ROOT / "artifacts/b-study-sdk-20261126T144703-0a91/B-docker-fixture/checkpoint.npz",
    "C": ROOT / "artifacts/c-study-sdk-20261129T022949-492a/C-docker-sampler/checkpoint.npz",
}


def output_vector(output):
    if isinstance(output, dict):
        return np.asarray([output["value"]])
    return np.asarray([item["score"] for item in output])


def main() -> int:
    from zhixun import prediction_runtime

    results = {}
    metrics = {}
    for task in "ABC":
        verify_inputs(task, ROOT)
        checkpoint = CHECKPOINTS[task]
        panel = ROOT / f"data/{task}/validation.jsonl"
        rows = [json_value(line) for line in panel.read_bytes().decode("utf-8").splitlines() if line.strip()]
        model = load_prediction_model(checkpoint)
        schema = CompiledInputSchema(model.meta["paths"])
        for row in rows:
            paths, values = flatten(row["inputs"])
            if paths != model.meta["paths"]:
                raise ValueError("reference feature schema changed")
            np.testing.assert_array_equal(schema.values(row["inputs"]), values)

        count = 5000
        order = np.arange(count) % len(rows)
        samples = [SimpleNamespace(task=model.meta["task"], inputs=rows[index]["inputs"]) for index in order]
        os.environ["CONTEST_ARTIFACT_PATH"] = str(checkpoint)
        os.environ["DRIFTGUARD_C_CACHED_HEALTH"] = "1"
        os.environ["DRIFTGUARD_FAST_SINGLE_ROW_LGBM"] = "0"

        os.environ["DRIFTGUARD_FAST_INPUT_SCHEMA"] = "0"
        prediction_runtime._MODELS.clear(); prediction_runtime._SCHEMAS.clear()
        cpu = time.process_time(); wall = time.perf_counter()
        reference = [output_vector(prediction_runtime.predict(sample, checkpoint.parent)) for sample in samples]
        reference_cpu = time.process_time() - cpu; reference_wall = time.perf_counter() - wall

        os.environ["DRIFTGUARD_FAST_INPUT_SCHEMA"] = "1"
        prediction_runtime._MODELS.clear(); prediction_runtime._SCHEMAS.clear()
        cpu = time.process_time(); wall = time.perf_counter()
        candidate = [output_vector(prediction_runtime.predict(sample, checkpoint.parent)) for sample in samples]
        candidate_cpu = time.process_time() - cpu; candidate_wall = time.perf_counter() - wall

        reference_array = np.vstack(reference); candidate_array = np.vstack(candidate)
        np.testing.assert_array_equal(candidate_array, reference_array)
        reduction = 100.0 * (reference_cpu - candidate_cpu) / reference_cpu
        results[task] = {
            "public_rows_schema_parity": len(rows), "benchmark_callbacks": count,
            "reference_cpu_seconds": reference_cpu, "candidate_cpu_seconds": candidate_cpu,
            "reference_wall_seconds": reference_wall, "candidate_wall_seconds": candidate_wall,
            "cpu_reduction_percent": reduction, "max_abs_output_delta": 0.0,
            "checkpoint_sha256": digest(checkpoint), "validation_sha256": digest(panel),
        }
        metrics.update({
            f"{task}/reference_cpu_seconds": reference_cpu,
            f"{task}/candidate_cpu_seconds": candidate_cpu,
            f"{task}/cpu_reduction_percent": reduction,
            f"{task}/parity_rows": len(rows),
            f"{task}/max_abs_output_delta": 0.0,
        })

    adopted = all(results[task]["cpu_reduction_percent"] > 20 for task in "ABC")
    metrics["decision/adopted"] = int(adopted)
    study = ROOT / "artifacts" / f"abc-study-phase10-fast-input-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:4]}"
    arm = study / "ABC-fast-input-schema"
    arm.mkdir(parents=True)
    result = {
        "status": "completed", "selected": "candidate" if adopted else "reference",
        "scope": "authorized fixed public A/B/C panels; callback CPU; no fitting",
        "tasks": results,
        "publish_configuration": {
            "task": "ABC", "strategy": "precompiled exact input schema",
            "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "seed": 42, "fit_rows": 0, "benchmark_callbacks_per_task": 5000,
            "new_annotation_rows": 0,
            "adoption_conditions": "all outputs bit-identical and callback CPU falls at least 20% for each task",
        },
        "publish_metrics": [{"step": 1, "metrics": metrics}],
    }
    write_json(arm / "result.json", result)
    print(json.dumps({"study": str(study), **result}, ensure_ascii=False), flush=True)
    return int(not adopted)


if __name__ == "__main__":
    raise SystemExit(main())
