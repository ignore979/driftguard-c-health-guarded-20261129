"""Compare the original all-row QDA formula with exact Toluene-only execution."""

from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zhixun.data import digest, load_dataset, verify_inputs, write_json
from zhixun.gas_current_qda import KEY, enable_current_qda, qda_logits, score_features
from zhixun.stage_calibration import CalibratedGasModel, enable_calibration
from zhixun.a_gas_runtime import enable_gas_head
from zhixun.vendor.model import Model


CHECKPOINT = ROOT / "artifacts/a-study-sdk-20261129T084121-5f46/A-docker-sampler/checkpoint.npz"


def original_predict(model, x):
    base = CalibratedGasModel.predict(model, x)
    if not len(x):
        return base
    p = model.meta[KEY]
    logits = ((1 - p["alpha"]) * np.log(np.maximum(base, 1e-300))
              + p["alpha"] * qda_logits(score_features(model, x), p) / p["temperature"])
    logits -= logits.max(axis=1, keepdims=True)
    probability = np.exp(logits); probability /= probability.sum(axis=1, keepdims=True)
    mask = base.argmax(axis=1) == model.meta["classes"].index("Toluene")
    output = base.copy(); output[mask] = probability[mask]
    return output


def main() -> int:
    verify_inputs("A", ROOT)
    model = enable_current_qda(enable_calibration(enable_gas_head(Model.load(CHECKPOINT))))
    panel = ROOT / "data/A/validation.jsonl"
    data = load_dataset(panel, model, "A")
    expected = original_predict(model, data.x)
    actual = model.predict(data.x)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)
    order = np.arange(5000) % len(data.x)

    cpu = time.process_time(); wall = time.perf_counter()
    reference = np.vstack([original_predict(model, data.x[i:i + 1]) for i in order])
    reference_cpu = time.process_time() - cpu; reference_wall = time.perf_counter() - wall
    cpu = time.process_time(); wall = time.perf_counter()
    candidate = np.vstack([model.predict(data.x[i:i + 1]) for i in order])
    candidate_cpu = time.process_time() - cpu; candidate_wall = time.perf_counter() - wall
    np.testing.assert_allclose(candidate, reference, rtol=0.0, atol=1e-12)
    reduction = 100 * (reference_cpu - candidate_cpu) / reference_cpu

    study = ROOT / "artifacts" / f"a-study-phase10-sparse-qda-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:4]}"
    arm = study / "A-sparse-Toluene-QDA"
    arm.mkdir(parents=True)
    result = {
        "status": "completed", "selected": "candidate" if reduction > 20 else "reference",
        "scope": "authorized fixed public A panel; prediction-only; no fitting",
        "quality_rows": len(data.x), "benchmark_callbacks": len(order),
        "reference_cpu_seconds": reference_cpu, "candidate_cpu_seconds": candidate_cpu,
        "reference_wall_seconds": reference_wall, "candidate_wall_seconds": candidate_wall,
        "cpu_reduction_percent": reduction,
        "max_abs_prediction_delta": float(np.max(np.abs(candidate - reference))),
        "publish_configuration": {
            "task": "A", "strategy": "execute QDA only for base-Toluene rows",
            "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "seed": 42, "fit_rows": 0, "validation_sha256": digest(panel),
            "checkpoint_sha256": digest(CHECKPOINT), "new_annotation_rows": 0,
            "adoption_conditions": "all probabilities match within 1e-12 and callback CPU falls at least 20%",
        },
        "publish_metrics": [{"step": 1, "metrics": {
            "parity/rows": len(data.x), "parity/max_abs_delta": float(np.max(np.abs(candidate - reference))),
            "reference/cpu_seconds": reference_cpu, "candidate/cpu_seconds": candidate_cpu,
            "resource/cpu_reduction_percent": reduction, "decision/adopted": int(reduction > 20),
        }}],
    }
    write_json(arm / "result.json", result)
    print(json.dumps({"study": str(study), **result}, ensure_ascii=False), flush=True)
    return int(result["selected"] != "candidate")


if __name__ == "__main__":
    raise SystemExit(main())
