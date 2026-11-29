"""Measure exact execution-only speedups without changing any training work."""

from __future__ import annotations

from contextlib import ExitStack
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from zhixun import prediction_runtime
from zhixun.b_residual import fit_residual_outputs
from zhixun.b_round_model import continue_b
import zhixun.b_residual_tail as b_tail
import zhixun.c_cached_health as cached_health
from zhixun.c_health_projection import KEY as HEALTH
from zhixun.c_health_route import KEY as ROUTE
from zhixun.c_round_model import OPERATING_SETTING
from zhixun.contest_next_runtime import load_model
from zhixun.data import digest, load_dataset, write_json
from zhixun.gas_current_qda import KEY as QDA, qda_logits, score_features
from zhixun.generalization_readout import KEY as OLD, base_predict, correction
from zhixun.phase2_models import physical_features
from zhixun.stage_calibration import CalibratedGasModel
from zhixun.vendor.data import json_value


CHECKPOINTS = {
    'A': ROOT/'artifacts/a-study-sdk-20261129T084121-5f46/A-docker-sampler/checkpoint.npz',
    'B': ROOT/'artifacts/b-study-sdk-20261126T144703-0a91/B-docker-fixture/checkpoint.npz',
    'C': ROOT/'artifacts/c-study-sdk-20261129T022949-492a/C-docker-sampler/checkpoint.npz',
}


def old_a_predict(self, x):
    base = CalibratedGasModel.predict(self, x)
    if not len(x):
        return base
    p = self.meta[QDA]
    logits = ((1-p['alpha'])*np.log(np.maximum(base, 1e-300))
              + p['alpha']*qda_logits(score_features(self, x), p)/p['temperature'])
    logits -= logits.max(axis=1, keepdims=True)
    probability = np.exp(logits); probability /= probability.sum(axis=1, keepdims=True)
    if p['toluene_only']:
        mask = base.argmax(axis=1) == self.meta['classes'].index('Toluene')
        out = base.copy(); out[mask] = probability[mask]
        return out
    return probability


def uncached_physical(model, x):
    if hasattr(model, '_physical_ratio_pairs'):
        delattr(model, '_physical_ratio_pairs')
    return physical_features(model, x)


def old_c_readout(model, x, payload, base, cache):
    z = physical_features(model, x)
    regime = np.rint(x[:, model.meta['paths'].index(OPERATING_SETTING)]).astype(int)
    normalized = np.zeros_like(x)
    for key in np.unique(regime):
        center, scale = cache[0].get(str(key), cache[1]); mask = regime == key
        normalized[mask] = (x[mask]-center)/scale
    z = np.column_stack((z, np.clip(normalized, -100, 100)))
    return np.ascontiguousarray(np.column_stack((z, base/model.meta['target_scale'])), dtype=np.float32)


def old_c_projected(model, x, payload, base):
    sensor = x[:, payload['sensor_indices']]
    regime = np.rint(x[:, model.meta['paths'].index(OPERATING_SETTING)]).astype(int)
    width = len(payload['sensor_indices']) if payload['white'] else 0
    out = np.zeros((len(x), width+6)); cache = model._health_arrays
    for key in np.unique(regime):
        center, scale, matrix, coefficients, prototypes = cache[0].get(str(key), cache[1])
        mask = regime == key; z = np.clip((sensor[mask]-center)/scale, -20, 20)
        white = z@matrix; linear = np.c_[z, np.ones(len(z))]@coefficients
        distances = np.column_stack([np.mean(((z-prototype)@matrix)**2, axis=1)
                                     for prototype in prototypes])
        out[mask] = np.column_stack((white, linear, distances)) if payload['white'] else np.column_stack((linear, distances))
    return np.ascontiguousarray(np.column_stack((old_c_readout(model, x, payload['head'], base,
                                                               model._health_readout_arrays), out)), dtype=np.float32)


def old_c_predict(self, x):
    base = base_predict(self, x)
    if not len(base):
        return base
    regime = np.rint(x[:, self._health_setting_column]).astype(int)
    selected = np.isin(regime, self.meta[ROUTE]['new_head_conditions']); out = np.empty_like(base)
    if np.any(selected):
        p = self.meta[HEALTH]
        raw = self.health_booster.predict(old_c_projected(self, x[selected], p, base[selected]), num_threads=1)
        out[selected] = correction(base[selected], raw, p['head'])
    if np.any(~selected):
        p = self.meta[OLD]
        raw = self.generalization_booster.predict(old_c_readout(self, x[~selected], p, base[~selected],
                                                                self._old_readout_arrays), num_threads=1)
        out[~selected] = correction(base[~selected], raw, p)
    if not np.isfinite(out).all():
        raise ValueError('invalid reference health output')
    return out


def vector(value):
    if isinstance(value, dict):
        return [value['value']]
    return [item['score'] for item in value]


def callbacks(task, samples, checkpoint, reference):
    prediction_runtime._MODELS.clear(); prediction_runtime._SCHEMAS.clear()
    os.environ['CONTEST_ARTIFACT_PATH'] = str(checkpoint)
    os.environ['DRIFTGUARD_C_CACHED_HEALTH'] = '1'
    os.environ['DRIFTGUARD_FAST_INPUT_SCHEMA'] = '0' if reference else '1'
    with ExitStack() as stack:
        if reference and task == 'A':
            stack.enter_context(patch('zhixun.gas_current_qda.ScoreQDAModel.predict', old_a_predict))
        elif reference and task == 'B':
            stack.enter_context(patch('zhixun.stage_calibration.physical_features', uncached_physical))
        elif reference and task == 'C':
            stack.enter_context(patch.object(cached_health.CachedHealthModel, 'predict', old_c_predict))
        cpu = time.process_time(); wall = time.perf_counter()
        values = [vector(prediction_runtime.predict(sample, checkpoint.parent)) for sample in samples]
        return np.asarray(values), time.process_time()-cpu, time.perf_counter()-wall


def old_b_fit(model, x, y, weights, *, parent_width, penalty):
    fit_residual_outputs(model, x, y, weights, parent_width=parent_width, penalty=penalty)
    return model.forward(model.normalized(x))[0]


def main() -> int:
    tasks = {}; metrics = {}
    for task, checkpoint in CHECKPOINTS.items():
        panel = ROOT/f'data/{task}/validation.jsonl'
        rows = [json_value(line) for line in panel.read_text(encoding='utf-8').splitlines() if line]
        model = load_model(checkpoint)
        count = max(5000, len(rows))
        samples = [SimpleNamespace(task=model.meta['task'], inputs=rows[i % len(rows)]['inputs']) for i in range(count)]
        before, before_cpu, before_wall = callbacks(task, samples, checkpoint, True)
        after, after_cpu, after_wall = callbacks(task, samples, checkpoint, False)
        np.testing.assert_array_equal(after, before)
        reduction = 100*(before_cpu-after_cpu)/before_cpu
        tasks[task] = {'public_rows':len(rows), 'callbacks':count, 'reference_cpu_seconds':before_cpu,
                       'candidate_cpu_seconds':after_cpu, 'reference_wall_seconds':before_wall,
                       'candidate_wall_seconds':after_wall, 'cpu_reduction_percent':reduction,
                       'max_abs_output_delta':0.0, 'checkpoint_sha256':digest(checkpoint),
                       'validation_sha256':digest(panel)}
        metrics.update({f'{task}/reference_cpu_seconds':before_cpu, f'{task}/candidate_cpu_seconds':after_cpu,
                        f'{task}/cpu_reduction_percent':reduction, f'{task}/max_abs_output_delta':0.0})

    parent = load_model(ROOT/'data/B/checkpoint.npz')
    training = load_dataset(ROOT/'data/B/train.jsonl', parent, 'B')
    continue_b(parent, training.x, training.y)
    timings = {'reference':[], 'candidate':[]}; exact = None
    for kind in ('candidate','reference','reference','candidate','candidate','reference'):
        started = time.process_time()
        if kind == 'reference':
            with patch.object(b_tail, 'fit_residual_outputs', old_b_fit):
                result = continue_b(parent, training.x, training.y)
        else:
            result = continue_b(parent, training.x, training.y)
        timings[kind].append(time.process_time()-started)
        if exact is None:
            exact = result
        else:
            if result[1] != exact[1] or result[0].meta != exact[0].meta:
                raise ValueError('B exact training audit differs')
            for name in result[0].params:
                np.testing.assert_array_equal(result[0].params[name], exact[0].params[name])
    training_result = {'reference_cpu_median':statistics.median(timings['reference']),
                       'candidate_cpu_median':statistics.median(timings['candidate']),
                       'reference_trials':timings['reference'], 'candidate_trials':timings['candidate'],
                       'max_abs_parameter_delta':0.0}
    training_result['cpu_reduction_percent'] = 100*(training_result['reference_cpu_median']-
                                                     training_result['candidate_cpu_median'])/training_result['reference_cpu_median']
    metrics.update({'B_training/reference_cpu_median':training_result['reference_cpu_median'],
                    'B_training/candidate_cpu_median':training_result['candidate_cpu_median'],
                    'B_training/cpu_reduction_percent':training_result['cpu_reduction_percent'],
                    'B_training/max_abs_parameter_delta':0.0})
    adopted = all(tasks[t]['cpu_reduction_percent'] > 0 for t in 'ABC') and training_result['cpu_reduction_percent'] > 0
    metrics['decision/adopted'] = int(adopted)
    study = ROOT/'artifacts'/f'abc-study-phase10-exact-efficiency-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:4]}'
    arm = study/'ABC-exact-execution'; arm.mkdir(parents=True)
    result = {'status':'completed','selected':'candidate' if adopted else 'reference',
              'scope':'fixed public schemas and authorized B training; all rounds/trees/gradients retained',
              'tasks':tasks,'B_training':training_result,
              'publish_configuration':{'task':'ABC','strategy':'exact execution-path optimization',
                  'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  'seed':42,'new_annotation_rows':0,
                  'adoption_conditions':'bit-exact public callback outputs, bit-exact B trained state, lower CPU in A/B/C and B training'},
              'publish_metrics':[{'step':1,'metrics':metrics}]}
    write_json(arm/'result.json',result)
    print(json.dumps({'study':str(study),**result},ensure_ascii=False),flush=True)
    return int(not adopted)


if __name__ == '__main__':
    raise SystemExit(main())
