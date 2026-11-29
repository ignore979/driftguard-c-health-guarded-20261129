"""Screen B failure-safety tree budgets with full training and fixed public validation."""

from __future__ import annotations

from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zhixun.b_round_model import continue_b, measure_b
from zhixun.contest_next_runtime import load_model
from zhixun.data import digest, load_dataset, verify_inputs, write_json
from zhixun.stage_calibration import fit_bearing_safety


def main() -> int:
    verify_inputs("B", ROOT)
    source = ROOT / "data/B/checkpoint.npz"
    parent = load_model(source)
    training = load_dataset(ROOT / "data/B/train.jsonl", parent, "B")
    validation = load_dataset(ROOT / "data/B/validation.jsonl", parent, "B")
    continued, _, continuation = continue_b(parent, training.x, training.y, deadline=math.inf)

    arms = {}
    for trees in (40, 80, 120, 160):
        cpu = time.process_time(); wall = time.perf_counter()
        import lightgbm as lgb
        import copy
        import base64
        import hashlib
        import zlib
        from zhixun.stage_calibration import SAFETY_KEY, enable_calibration, physical_features
        label = (training.y < 100).astype(float)
        booster = lgb.train({'objective':'binary','verbosity':-1,'seed':42,'num_threads':1,'deterministic':True,
                             'force_col_wise':True,'learning_rate':.04,'num_leaves':15,'max_depth':5,
                             'min_data_in_leaf':50,'lambda_l2':40.,'max_bin':63},
                            lgb.Dataset(physical_features(continued, training.x), label=label), num_boost_round=trees)
        native = booster.model_to_string().encode()
        raw = copy.deepcopy(continued)
        raw.meta[SAFETY_KEY] = {'threshold':.75,'strength':.75,'sha256':hashlib.sha256(native).hexdigest(),
                                'state':base64.b64encode(zlib.compress(native)).decode()}
        candidate = enable_calibration(raw)
        fit = {'strategy':'bearing_failure_safety','threshold':.75,'strength':.75,'trees':trees,
               'fit_rows':len(training.y),'positive_rows':int(label.sum()),'seed':42}
        fit_cpu = time.process_time() - cpu; fit_wall = time.perf_counter() - wall
        metrics = measure_b(candidate.predict(validation.x), validation.y)
        arms[str(trees)] = {"trees": trees, "fit_cpu_seconds": fit_cpu, "fit_wall_seconds": fit_wall,
                            "overall": metrics["overall"], "near_failure": metrics["near_failure"], "fit": fit}

    reference = arms["160"]
    eligible = [item for item in arms.values()
                if item["overall"]["rmse"] <= reference["overall"]["rmse"]
                and item["overall"]["mae"] <= reference["overall"]["mae"]
                and item["near_failure"]["rmse"] <= reference["near_failure"]["rmse"]
                and item["near_failure"]["overestimate_p95"] <= reference["near_failure"]["overestimate_p95"]]
    selected = min(eligible, key=lambda item: item["trees"])
    reduction = 100 * (reference["fit_cpu_seconds"] - selected["fit_cpu_seconds"]) / reference["fit_cpu_seconds"]

    study = ROOT / "artifacts" / f"b-study-phase10-safety-budget-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:4]}"
    arm = study / "B-safety-tree-budget"
    arm.mkdir(parents=True)
    result = {
        "status": "completed", "selected": "candidate" if selected["trees"] < 160 else "reference",
        "selected_trees": selected["trees"], "reference_trees": 160,
        "fit_cpu_reduction_percent": reduction, "arms": arms,
        "scope": "authorized train split fitting and fixed public validation; full B continuation retained",
        "publish_configuration": {
            "task": "B", "strategy": "full failure-safety training tree-budget screen",
            "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "seed": 42, "train_sha256": digest(ROOT / "data/B/train.jsonl"),
            "validation_sha256": digest(ROOT / "data/B/validation.jsonl"), "new_annotation_rows": 0,
            "adoption_conditions": "overall RMSE/MAE and near-failure RMSE/overestimate-P95 no worse than 160 trees",
        },
        "publish_metrics": [{"step": trees, "metrics": {
            "validation/rmse": item["overall"]["rmse"], "validation/mae": item["overall"]["mae"],
            "near/rmse": item["near_failure"]["rmse"],
            "near/overestimate_p95": item["near_failure"]["overestimate_p95"],
            "training/cpu_seconds": item["fit_cpu_seconds"],
            "decision/adopted": int(trees == selected["trees"]),
        }} for trees, item in ((int(key), value) for key, value in arms.items())],
    }
    write_json(arm / "result.json", result)
    print(json.dumps({"study": str(study), **result}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
