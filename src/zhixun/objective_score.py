"""Exact public objective-score arithmetic from the 2026-11-29 announcement.

Frozen baselines, references, stage boundaries and drift-event positions remain
explicit inputs.  The module never guesses organizer-private values.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence


TASKS = ("A", "B", "C")


def clip01(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("score input must be finite")
    return min(1.0, max(0.0, float(value)))


def stage_gain(task: str, measured: float, baseline: float, reference: float) -> float:
    """Return the organizer's unclipped stage gain G."""
    if task not in TASKS:
        raise ValueError("task must be A, B or C")
    values = (measured, baseline, reference)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("stage metrics must be finite")
    denominator = reference - baseline if task == "A" else baseline - reference
    if denominator <= 0:
        raise ValueError("reference must improve on baseline in the task direction")
    numerator = measured - baseline if task == "A" else baseline - measured
    return float(numerator / denominator)


def package_gains(task: str, measured: Sequence[float], baseline: float, reference: float) -> list[float]:
    if not measured:
        raise ValueError("each package needs at least one stage")
    return [stage_gain(task, value, baseline, reference) for value in measured]


def mean_performance_score(gains: Mapping[str, Sequence[float]]) -> float:
    _validate_packages(gains)
    return 15.0 * sum(clip01(sum(gains[task]) / len(gains[task])) for task in TASKS) / 3.0


def worst_stage_score(gains: Mapping[str, Sequence[float]]) -> float:
    _validate_packages(gains)
    return 5.0 * sum(clip01(min(gains[task])) for task in TASKS) / 3.0


def recovered(task: str, current: float, pre_drift: float) -> bool:
    if task == "A":
        return current >= pre_drift * 0.90
    if task in {"B", "C"}:
        return current <= pre_drift / 0.90
    raise ValueError("task must be A, B or C")


def package_recovery_score(task: str, stages: Sequence[float], drift_starts: Sequence[int]) -> float:
    """Score one package. drift_starts are zero-based first post-drift stages."""
    if not stages:
        raise ValueError("recovery needs stages")
    starts = list(drift_starts)
    if not starts:
        return 5.0
    if starts != sorted(set(starts)) or any(index <= 0 or index >= len(stages) for index in starts):
        raise ValueError("drift starts must be unique sorted noninitial stage indices")
    event_scores = []
    for position, start in enumerate(starts):
        stop = starts[position + 1] if position + 1 < len(starts) else len(stages)
        pre = stages[start - 1]
        score = 0.0
        for index in range(start, stop):
            if recovered(task, stages[index], pre):
                score = 5.0 / (index - start + 1)
                break
        event_scores.append(score)
    return sum(event_scores) / len(event_scores)


def recovery_score(stages: Mapping[str, Sequence[float]], drift_starts: Mapping[str, Sequence[int]]) -> float:
    if set(stages) != set(TASKS) or set(drift_starts) != set(TASKS):
        raise ValueError("recovery input must contain A, B and C")
    return sum(package_recovery_score(task, stages[task], drift_starts[task]) for task in TASKS) / 3.0


def package_stability_score(task: str, historical_pairs: Sequence[tuple[float, float]]) -> float:
    """Pairs are (metric when selected, final-model metric on the same old batch)."""
    if not historical_pairs:
        return 5.0
    points = []
    for then, final in historical_pairs:
        if not math.isfinite(then) or not math.isfinite(final) or then < 0 or final < 0:
            raise ValueError("stability metrics must be finite and nonnegative")
        if task == "A":
            ratio = 1.0 if then == 0 else final / then
        elif task in {"B", "C"}:
            ratio = 1.0 if final == 0 else then / final
        else:
            raise ValueError("task must be A, B or C")
        points.append(5.0 * clip01(ratio / 0.95))
    return sum(points) / len(points)


def stability_score(historical_pairs: Mapping[str, Sequence[tuple[float, float]]]) -> float:
    if set(historical_pairs) != set(TASKS):
        raise ValueError("stability input must contain A, B and C")
    return sum(package_stability_score(task, historical_pairs[task]) for task in TASKS) / 3.0


@dataclass(frozen=True)
class ResourceCost:
    cpu_core_seconds: float
    gpu_seconds: float = 0.0
    settled_tokens: int = 0
    released_labels: int = 0

    def value(self) -> float:
        values = (self.cpu_core_seconds, self.gpu_seconds, self.settled_tokens, self.released_labels)
        if any(not math.isfinite(float(value)) or value < 0 for value in values):
            raise ValueError("resource components must be finite and nonnegative")
        cost = (
            self.cpu_core_seconds / 3600.0
            + self.gpu_seconds / 3600.0
            + self.settled_tokens / 1_000_000.0
            + self.released_labels / 1000.0
        )
        if cost <= 0:
            raise ValueError("organizer resource cost must be positive")
        return float(cost)


def benefit(gains: Mapping[str, Sequence[float]]) -> float:
    _validate_packages(gains)
    value = sum(sum(gains[task]) / len(gains[task]) for task in TASKS) / 3.0
    if abs(value) <= 1e-12:
        value = 0.0
    return max(float(value), 0.0)


def raw_efficiency(gains: Mapping[str, Sequence[float]], cost: ResourceCost) -> float:
    return benefit(gains) / cost.value()


def resource_points(own_benefit: float, own_efficiency: float, peer_best_efficiencies: Iterable[float]) -> float:
    """Return rank points, assigning average rank to exact ties."""
    peers = [float(value) for value in peer_best_efficiencies]
    if any(not math.isfinite(value) or value < 0 for value in peers):
        raise ValueError("peer efficiencies must be finite and nonnegative")
    if own_benefit <= 0:
        return 0.0
    if not math.isfinite(own_efficiency) or own_efficiency < 0:
        raise ValueError("own efficiency must be finite and nonnegative")
    if not peers:
        return 5.0
    values = [own_efficiency, *peers]
    higher = sum(value > own_efficiency for value in values)
    tied = sum(value == own_efficiency for value in values)
    rank = higher + (tied + 1.0) / 2.0
    count = len(values)
    return float(max(1, 5 - math.floor(5 * (rank - 1) / (count - 1))))


def _validate_packages(gains: Mapping[str, Sequence[float]]) -> None:
    if set(gains) != set(TASKS):
        raise ValueError("gain input must contain A, B and C")
    for task in TASKS:
        if not gains[task] or any(not math.isfinite(float(value)) for value in gains[task]):
            raise ValueError("each package needs finite stage gains")
