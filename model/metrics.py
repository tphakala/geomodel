"""Validation metric helpers for BirdNET Geomodel."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple


# Component weights: (metric_key, weight)
# Values are transformed to [0, 1] where higher = better.
_GEOSCORE_COMPONENTS: List[Tuple[str, float]] = [
    ('map',                0.20),
    ('f1_10',              0.20),
    ('list_ratio_10',      0.15),
    ('watchlist_mean_ap',  0.10),
    ('holdout_map',        0.10),
    ('map_density_ratio',  0.20),
    ('pred_density_corr',  0.05),
]

_GEOSCORE_WEIGHTS: Dict[str, float] = dict(_GEOSCORE_COMPONENTS)


def _component_value(key: str, raw: float) -> float:
    """Transform a raw metric into its [0, 1] GeoScore contribution.

    - map, f1_10, watchlist_mean_ap, holdout_map: used directly (already [0, 1])
    - list_ratio_10: exp(-|log(r)|) — symmetric penalty around ratio=1,
      equivalent to min(r, 1/r); never collapses to zero for finite ratios
    - map_density_ratio: min(r, 1/r) — peaks at 1.0 for perfect
      sparse/dense balance; penalizes both sparse-dominant and dense-dominant
      bias symmetrically
    - pred_density_corr: 1 - |r| — lower absolute correlation is better
    """
    if key == 'list_ratio_10':
        # Symmetric penalty for over/under prediction around ratio=1.
        # exp(-|log(r)|) = min(r, 1/r): smooth, never zero for finite r.
        return math.exp(-abs(math.log(max(raw, 1e-8))))
    if key == 'map_density_ratio':
        # Perfect balance (ratio=1.0) scores 1.0; deviations in either
        # direction are penalized equally.  Prevents gaming via
        # aggressive propagation that makes sparse > dense.
        return min(raw, 1.0 / max(raw, 1e-8))
    if key == 'pred_density_corr':
        # Lower absolute correlation is better.
        return max(0.0, 1.0 - abs(raw))
    return float(raw)


def compute_geoscore(
    metrics: Dict[str, float],
    expected_keys: Optional[Iterable[str]] = None,
) -> float:
    """Compute the GeoScore composite quality metric.

    Two denominator policies:

    - ``expected_keys is None`` (default, ad-hoc scoring): missing components
      are skipped and the *present* weights are renormalized. Convenient for
      one-off scoring, but the denominator depends on which components happen to
      be present, so scores are NOT comparable across runs/epochs when a
      component flickers in and out (e.g. ``holdout_map`` only on holdout
      epochs, or a density metric that is NaN on small validation sets).

    - ``expected_keys`` given (best-checkpoint selection during training): the
      denominator is the *fixed* sum of weights over ``expected_keys`` — the
      components the run is expected to produce every validation epoch. An
      expected-but-missing component contributes 0 to the numerator (a
      consistent penalty) instead of silently shrinking the denominator, so
      GeoScore stays comparable across epochs and best-model selection compares
      like with like. Components outside ``expected_keys`` are ignored.

    The denominator policy is the only difference; component transforms are
    identical in both modes (see :func:`_component_value`).
    """
    if expected_keys is not None:
        components = [(k, _GEOSCORE_WEIGHTS[k])
                      for k in expected_keys if k in _GEOSCORE_WEIGHTS]
        fixed_denom = sum(w for _, w in components)
        if fixed_denom <= 0:
            return 0.0
        numerator = 0.0
        for key, weight in components:
            raw = metrics.get(key, float('nan'))
            if raw is None or math.isnan(raw):
                continue  # expected but absent → contributes 0 (constant denom)
            numerator += _component_value(key, raw) * weight
        return numerator / fixed_denom

    # Legacy renormalizing behaviour (no fixed component set supplied).
    scored: List[Tuple[float, float]] = []
    for key, weight in _GEOSCORE_COMPONENTS:
        raw = metrics.get(key, float('nan'))
        if raw is None or math.isnan(raw):
            continue
        scored.append((_component_value(key, raw), weight))

    if not scored:
        return 0.0

    total_weight = sum(w for _, w in scored)
    return sum(v * w for v, w in scored) / total_weight
