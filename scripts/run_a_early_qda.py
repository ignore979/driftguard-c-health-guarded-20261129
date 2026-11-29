"""Test score-aligned early QDA: standard round-1 candidate, then guarded QDA."""
from __future__ import annotations

from datetime import UTC, datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / ".research-deps")]
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["DRIFTGUARD_A_GAIN_CALIBRATION"] = "1"

import numpy as np

from run_phase2_models import measured, metadata, rows, stages
from run_takeover_study import record, scalar_points
from zhixun.contest_next_runtime import candidate_for, load_model, measurements
from zhixun.data import digest, load_dataset, verify_inputs, verify_split, write_json
from zhixun.gas_current_qda import fit_current_qda


def main() -> None:
    initial = load_model(ROOT / "data/A/checkpoint.npz")
    training, validation = [
        load_dataset(ROOT / f"data/A/{split}.jsonl", initial, "A")
        for split in ("train", "validation")
    ]
    verify_split(training, validation)
    study = ROOT / "artifacts" / f"a-study-phase9-early-qda-{datetime.now(UTC):%Y%m%dT%H%M%S}"
    study.mkdir()
    config = {
        "task": "A",
        "seed": 42,
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": digest(Path(__file__)),
        "model_sha256": digest(ROOT / "src/zhixun/gas_current_qda.py"),
        "data": verify_inputs("A", ROOT),
        "comparison": "retained round1 standard candidate versus the same train-only guarded QDA applied immediately rather than at round10",
        "adoption_conditions": "strict F1 over standard and initial parent; accuracy nondecrease; Toluene precision/recall and worst present class F1 nondecrease; worst source proxy nondecrease",
        "score_alignment": "earlier adoption weakly dominates later adoption for mean stage gain and recovery while retaining the same final predictor",
        "scope": "authorized training plus fixed public validation; no hidden/formal evaluation; public not used for fitting",
        "sampler_calls": 0,
        "new_annotations": 0,
    }
    write_json(study / "registration.json", config)
    print("STUDY", study, flush=True)

    def experiment(folder, recorder):
        deadline = time.monotonic() + 180
        standard, losses, standard_info = candidate_for("A", initial, training, 1, deadline)
        print("STANDARD_READY", "a_gas_head" in standard.meta, flush=True)
        qda_started = time.process_time()
        candidate, fit = fit_current_qda(standard, training.x, training.y, alpha=.15, toluene_only=True)
        qda_cpu = time.process_time() - qda_started
        print("QDA_READY", qda_cpu, flush=True)
        vg = metadata("A", "validation")
        vs = stages("A", rows("A", "validation"))
        parent_metrics = measured("A", initial, validation, vg, vs)
        standard_metrics = measured("A", standard, validation, vg, vs)
        candidate_metrics = measured("A", candidate, validation, vg, vs)
        labels = initial.meta["classes"]
        parent_overall, parent_classes = measurements("A", initial, validation)
        standard_overall, standard_classes = measurements("A", standard, validation)
        after, classes = measurements("A", candidate, validation)
        checks = {
            "macro_f1_strict_vs_standard": after["macro_f1"] > standard_overall["macro_f1"] + 1e-12,
            "macro_f1_strict_vs_parent": after["macro_f1"] > parent_overall["macro_f1"] + 1e-12,
            "accuracy_not_worse_vs_standard": after["accuracy"] >= standard_overall["accuracy"],
            "Toluene_precision_not_worse": classes["Toluene"]["precision"] >= standard_classes["Toluene"]["precision"],
            "Toluene_recall_not_worse": classes["Toluene"]["recall"] >= standard_classes["Toluene"]["recall"],
            "worst_present_class_F1_not_worse": min(classes[label]["f1"] for label in labels if standard_classes[label]["support"] > 0)
                >= min(standard_classes[label]["f1"] for label in labels if standard_classes[label]["support"] > 0),
            "worst_source_not_worse": candidate_metrics["stage_summary"]["worst_main"]
                >= standard_metrics["stage_summary"]["worst_main"] - 1e-12,
        }
        for label in labels:
            if standard_classes[label]["recall"] > 0:
                checks[f"positive_recall_{label}"] = classes[label]["recall"] > 0
        passed = all(checks.values())
        candidate.save(folder / "checkpoint.npz")
        late = [standard_overall["macro_f1"]] * 9 + [after["macro_f1"]]
        early = [after["macro_f1"]] * 10
        trajectory = {
            "round_proxy_only_not_official_stage": True,
            "late_mean_macro_f1": float(np.mean(late)),
            "early_mean_macro_f1": float(np.mean(early)),
            "late_worst_macro_f1": min(late),
            "early_worst_macro_f1": min(early),
            "dominates_each_position": all(new >= old for new, old in zip(early, late)),
        }
        recorder.log(0, scalar_points(parent_metrics, "initial"))
        recorder.log(1, scalar_points(standard_metrics, "standard_round1"))
        recorder.log(2, {**scalar_points(candidate_metrics, "early_qda"), "decision/adopted": int(passed), "resource/qda_cpu_seconds": qda_cpu})
        print("EARLY_QDA", standard_overall, "->", after, "PASS", passed, checks, flush=True)
        return {
            "initial": parent_metrics,
            "standard_round1": standard_metrics,
            "early_qda": candidate_metrics,
            "classes": {"standard": standard_classes, "early_qda": classes},
            "gate": {"pass": passed, "checks": checks},
            "trajectory_proxy": trajectory,
            "fit": fit,
            "standard_method": standard_info,
            "losses": losses,
            "checkpoint_sha256": digest(folder / "checkpoint.npz"),
            "status": "completed",
            "resources": {"qda_cpu_seconds": qda_cpu, "industrial_tokens": 0, "new_annotation_rows": 0},
        }

    record(study, "A-score-aligned-early-QDA", config, experiment)
    print("COMPLETE", study, flush=True)


if __name__ == "__main__":
    main()
