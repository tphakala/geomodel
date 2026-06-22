"""Tests for GeoScore composite metric (model/metrics.py).

Focus: the Bug B fix — when an ``expected_keys`` set is supplied the denominator
must be constant so scores stay comparable across epochs and best-checkpoint
selection cannot rank-flip purely because a component (e.g. ``holdout_map``)
appears on some epochs but not others.

Run directly (``python tests/test_metrics.py``) or via pytest.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.metrics import _GEOSCORE_WEIGHTS, compute_geoscore  # noqa: E402

# A fixed component set such as a run with a holdout loader would use.
EXPECTED = ['map', 'f1_10', 'list_ratio_10',
            'map_density_ratio', 'pred_density_corr', 'holdout_map']


def _base_metrics():
    return {
        'map': 0.50,
        'f1_10': 0.50,
        'list_ratio_10': 1.0,        # perfect -> 1.0
        'map_density_ratio': 1.0,    # perfect -> 1.0
        'pred_density_corr': 0.0,    # perfect -> 1.0
    }


def test_fixed_denominator_is_constant_wrt_holdout_presence():
    """Denominator must not change when holdout_map is absent vs present."""
    with_h = _base_metrics()
    with_h['holdout_map'] = 0.5
    without_h = _base_metrics()  # holdout_map missing

    # Adding a holdout_map equal to the (already 0.5-ish) blended level should
    # not move the score much, and removing it must NOT inflate the score via a
    # shrunk denominator. With a fixed denominator, the missing component simply
    # contributes 0, so the score without holdout must be <= the score with a
    # positive holdout value.
    s_with = compute_geoscore(with_h, expected_keys=EXPECTED)
    s_without = compute_geoscore(without_h, expected_keys=EXPECTED)
    assert s_without <= s_with + 1e-12, (s_without, s_with)

    # The absent component costs exactly its weight / fixed_denom in score.
    denom = sum(_GEOSCORE_WEIGHTS[k] for k in EXPECTED)
    expected_gap = (_component_contrib('holdout_map', 0.5)) / denom
    assert abs((s_with - s_without) - expected_gap) < 1e-9, (s_with, s_without, expected_gap)


def test_no_rank_flip_from_denominator():
    """A genuinely-better epoch must not be outranked just because it lacks
    holdout_map while a worse epoch has it.

    Epoch A: strong core metrics, holdout not yet evaluated (missing).
    Epoch B: weak core metrics, but holdout_map present.
    Under the old renormalizing denominator B could win purely because its
    denominator is larger-normalized; under the fixed denominator A wins.
    """
    epoch_a = {'map': 0.80, 'f1_10': 0.80, 'list_ratio_10': 1.0,
               'map_density_ratio': 1.0, 'pred_density_corr': 0.0}  # no holdout
    epoch_b = {'map': 0.20, 'f1_10': 0.20, 'list_ratio_10': 1.0,
               'map_density_ratio': 1.0, 'pred_density_corr': 0.0,
               'holdout_map': 0.20}

    a = compute_geoscore(epoch_a, expected_keys=EXPECTED)
    b = compute_geoscore(epoch_b, expected_keys=EXPECTED)
    assert a > b, (a, b)


def test_fixed_matches_legacy_when_all_present():
    """With every expected component present, the fixed-denominator result
    equals the legacy renormalized result (same numerator, same denominator)."""
    m = _base_metrics()
    m['holdout_map'] = 0.6
    m['watchlist_mean_ap'] = 0.6
    keys = ['map', 'f1_10', 'list_ratio_10', 'watchlist_mean_ap',
            'holdout_map', 'map_density_ratio', 'pred_density_corr']
    assert abs(compute_geoscore(m, expected_keys=keys) - compute_geoscore(m)) < 1e-9


def _component_contrib(key, raw):
    """Transformed contribution * weight, for assertion arithmetic."""
    from model.metrics import _component_value
    return _component_value(key, raw) * _GEOSCORE_WEIGHTS[key]


if __name__ == '__main__':
    test_fixed_denominator_is_constant_wrt_holdout_presence()
    test_no_rank_flip_from_denominator()
    test_fixed_matches_legacy_when_all_present()
    print("All GeoScore metric tests passed.")
