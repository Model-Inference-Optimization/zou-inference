"""CPU budget/cost policy used by the live task3 DSpark adapter.

The upstream allocator already admits every integer batch budget, hence fractional
average depths. This module adds online measured costs and optional exact rational
depth targets. It neither drafts tokens nor changes rejection sampling.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import math
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class BudgetSettings:
    target_depth: str | None = None
    depth_cap: str | None = None
    sample_every: int = 8
    pending_limit: int = 8
    ema_alpha: float = 0.2
    point_prior: float = 4.0
    log_every: int = 128

    def validate(self, max_depth: int) -> None:
        for value in (self.target_depth, self.depth_cap):
            if value is not None and not (0 <= Fraction(value) <= max_depth):
                raise ValueError(f"Depth must be between 0 and {max_depth}: {value}")
        if (self.target_depth is not None and self.depth_cap is not None
                and Fraction(self.target_depth) > Fraction(self.depth_cap)):
            raise ValueError("The target depth exceeds the configured depth cap")
        if self.sample_every < 1 or self.pending_limit < 1 or self.log_every < 1:
            raise ValueError("Sampling/log intervals and event ring capacity must be positive")
        if not (0 < self.ema_alpha <= 1) or self.point_prior < 0:
            raise ValueError("Invalid online cost weighting")


class FractionalBudget:
    """Error diffusion on a rational budget; never accumulates clipped work.

For a depth of 2.4 and one eligible request, five steps admit 2,2,3,2,3.
Requests with no scheduled drafts do not earn credit. Capacity clipping discards
unavailable integer tokens, so an empty/short step cannot cause a later burst.
"""
    def __init__(self, depth: str):
        value = Fraction(depth)
        if value < 0:
            raise ValueError("Negative target depth")
        self.numerator, self.denominator = value.numerator, value.denominator
        self.remainder = 0

    def next(self, eligible_requests: int, capacity: int) -> int:
        if eligible_requests < 0 or capacity < 0:
            raise ValueError("Negative request count or capacity")
        if eligible_requests == 0 or capacity == 0:
            return 0
        whole, self.remainder = divmod(
            self.remainder + self.numerator * eligible_requests, self.denominator
        )
        return min(whole, capacity)


@dataclass(frozen=True)
class Route:
    mode: str
    padded_tokens: int
    padded_requests: int


@dataclass(frozen=True)
class CostSample:
    route: Route
    num_tokens: int
    num_requests: int
    mean_context: float
    mixed_prefill: bool
    target_ms: float
    between_ms: float
    draft_ms: float

    @property
    def verification_ms(self) -> float:
        # Includes sampling/rejection and bookkeeping on the real critical path.
        return self.target_ms + self.between_ms


@dataclass
class _EMA:
    verify: float
    draft: float
    samples: int = 1

    def update(self, verify: float, draft: float, alpha: float) -> None:
        self.verify += alpha * (verify - self.verify)
        self.draft += alpha * (draft - self.draft)
        self.samples += 1


def _context_bin(value: float) -> int:
    return int(math.log2(max(1.0, value)))


class OnlineCostModel:
    """Calibrate profiled costs using completed CUDA events, by execution mode.

Costs are indexed by actual padded shape, so reducing logical tokens inside one
CUDA Graph bucket does not invent a target-forward saving. Context bins prevent
128K observations being applied indiscriminately to short-context work. A local
DP route is a prediction; measured costs include actual synchronized DP padding.
"""
    def __init__(self, settings: BudgetSettings):
        self.settings = settings
        self.groups: dict[tuple, _EMA] = {}
        self.points: dict[tuple, _EMA] = {}
        self.observations = 0
        self.invalid_observations = 0

    @staticmethod
    def _group(route: Route, context: float, mixed: bool, requests: int) -> tuple:
        return route.mode, _context_bin(context), mixed, _context_bin(requests)

    @staticmethod
    def _base(tables: tuple[np.ndarray, np.ndarray], route: Route,
              requests: int) -> tuple[float, float]:
        draft, verify = tables
        return (max(float(verify[min(route.padded_tokens, len(verify) - 1)]), 1e-6),
                max(float(draft[min(requests, len(draft) - 1)]), 1e-6))

    def observe(self, sample: CostSample, tables: tuple[np.ndarray, np.ndarray]) -> None:
        values = (sample.target_ms, sample.between_ms, sample.draft_ms,
                  sample.mean_context)
        if (not all(math.isfinite(x) and x >= 0 for x in values)
                or sample.verification_ms <= 0 or sample.draft_ms <= 0
                or sample.num_requests < 1 or sample.num_tokens < 1):
            self.invalid_observations += 1
            return
        base_verify, base_draft = self._base(tables, sample.route, sample.num_requests)
        verify_ratio = sample.verification_ms / base_verify
        draft_ratio = sample.draft_ms / base_draft
        group = self._group(sample.route, sample.mean_context,
                            sample.mixed_prefill, sample.num_requests)
        point = group + (sample.route.padded_tokens, sample.route.padded_requests)
        for mapping, key in ((self.groups, group), (self.points, point)):
            if key not in mapping:
                mapping[key] = _EMA(verify_ratio, draft_ratio)
            else:
                mapping[key].update(verify_ratio, draft_ratio, self.settings.ema_alpha)
        self.observations += 1

    def estimate(self, tables: tuple[np.ndarray, np.ndarray], route: Route,
                 requests: int, context: float, mixed: bool) -> float:
        verify, draft = self._base(tables, route, requests)
        group_key = self._group(route, context, mixed, requests)
        group = self.groups.get(group_key)
        if group is None:
            return verify + draft
        verify_scale, draft_scale = group.verify, group.draft
        point = self.points.get(group_key + (route.padded_tokens, route.padded_requests))
        if point is not None:
            weight = point.samples / (point.samples + self.settings.point_prior)
            verify_scale += weight * (point.verify - verify_scale)
            draft_scale += weight * (point.draft - draft_scale)
        return max(verify * verify_scale + draft * draft_scale, 1e-6)

    def summary(self) -> dict:
        return {"observations": self.observations,
                "invalid_observations": self.invalid_observations,
                "mode_context_groups": len(self.groups), "shape_points": len(self.points)}


@dataclass(frozen=True)
class BudgetDecision:
    budget: int
    eligible_requests: int
    effective_depth: float
    predicted_tokens_per_ms: float
    predicted_ms: float
    native_cost_budget: int
    max_budget: int
    cost_observations: int
    route: Route


class ContinuousBudgetPolicy:
    def __init__(self, settings: BudgetSettings, max_depth: int):
        settings.validate(max_depth)
        self.settings = settings
        self.max_depth = max_depth
        self.costs = OnlineCostModel(settings)
        self.target = FractionalBudget(settings.target_depth) if settings.target_depth is not None else None
        self.cap = FractionalBudget(settings.depth_cap) if settings.depth_cap is not None else None
        self.decisions = 0
        self.last: BudgetDecision | None = None

    def select(self, *, capacities: np.ndarray, confidence: np.ndarray,
               non_draft_tokens: int, sampling_requests: int,
               max_budget: int, tables: tuple[np.ndarray, np.ndarray],
               route_for_tokens: Callable[[int], Route], mean_context: float,
               mixed_prefill: bool) -> BudgetDecision:
        n = len(capacities)
        if confidence.shape != (n, self.max_depth):
            raise ValueError("Confidence/capacity shape mismatch")
        if (np.any(capacities < 0) or np.any(capacities > self.max_depth)
                or not np.all(np.isfinite(confidence))
                or np.any(confidence < 0) or np.any(confidence > 1)):
            raise ValueError("Invalid native draft capacities or confidence probabilities")
        max_budget = max(0, min(max_budget, int(capacities.sum()),
                                len(tables[1]) - non_draft_tokens - 1))
        eligible = int(np.count_nonzero(capacities))
        survival = np.cumprod(confidence.astype(np.float64), axis=1)
        valid = np.arange(self.max_depth)[None, :] < capacities[:, None]
        scores = np.sort(survival[valid])[::-1][:max_budget]
        expected = np.concatenate(([float(sampling_requests)],
                                   sampling_requests + np.cumsum(scores)))
        routes = [route_for_tokens(non_draft_tokens + b) for b in range(max_budget + 1)]
        # All candidate budgets sharing a padded shape reuse the same estimate.
        cached: dict[Route, float] = {}
        for route in routes:
            if route not in cached:
                cached[route] = self.costs.estimate(tables, route, n,
                                                   mean_context, mixed_prefill)
        costs = np.array([cached[route] for route in routes], dtype=np.float64)
        native_costs = tables[0][n] + tables[1][non_draft_tokens:non_draft_tokens + max_budget + 1]
        native_budget = int(np.argmax(expected / np.maximum(native_costs, 1e-6)))
        limit = self.cap.next(eligible, max_budget) if self.cap is not None else max_budget
        if self.target is not None:
            budget = min(limit, self.target.next(eligible, max_budget))
        else:
            budget = int(np.argmax(expected[:limit + 1] / costs[:limit + 1]))
        self.decisions += 1
        self.last = BudgetDecision(
            budget, eligible, budget / eligible if eligible else 0.0,
            float(expected[budget] / costs[budget]), float(costs[budget]),
            native_budget, max_budget, self.costs.observations, routes[budget])
        return self.last

    def summary(self) -> dict:
        return {"settings": asdict(self.settings), "decisions": self.decisions,
                "last": asdict(self.last) if self.last else None,
                "costs": self.costs.summary(),
                "draft_depth_is_fixed": self.max_depth,
                "budget_controls": "native_target_verification_only"}
