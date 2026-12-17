import math

import pytest
from eval_stats import mcnemar, mean_and_se, normal_ci, paired_difference, wilson_ci
from scipy import stats


def make_pair(both, a_only, b_only, neither):
    """Build two 0/1 result lists with the given agreement counts."""
    a = [1] * both + [1] * a_only + [0] * b_only + [0] * neither
    b = [1] * both + [0] * a_only + [1] * b_only + [0] * neither
    return a, b


def test_mean_and_se_simple():
    results = [1, 1, 1, 0]  # 3 right out of 4
    mean, se = mean_and_se(results)
    assert mean == 0.75
    assert se == pytest.approx(math.sqrt(0.75 * 0.25 / 4))


def test_normal_ci_breaks_at_100_percent():
    # 50/50 correct: the normal interval collapses to (1.0, 1.0). Assert that, to document the flaw.
    results = [1] * 50
    low, high = normal_ci(results)
    assert low == 1.0
    assert high == 1.0


def test_normal_ci_exceeds_1_near_100_percent():
    results = [1] * 49 + [0]
    _, high = normal_ci(results)
    assert high > 1.0


def test_wilson_matches_scipy():
    k, n = 50, 50
    expected = stats.binomtest(k, n).proportion_ci(method="wilson")
    results = [1] * k + [0] * (n - k)
    low, high = wilson_ci(results)
    assert low == pytest.approx(expected.low, 1e-4)
    assert high == pytest.approx(expected.high, 1e-4)


def test_q3_unpaired_not_significant():
    # 72% vs 68% on 200 questions, treated as independent:
    # compute the difference / its SE and assert |z| < 1.96
    a = [1] * 144 + [0] * 56  # (72%)
    b = [1] * 136 + [0] * 64  # (68%)
    mean_a, se_a = mean_and_se(a)
    mean_b, se_b = mean_and_se(b)
    mean_diff = mean_a - mean_b
    se_diff = math.sqrt(se_a**2 + se_b**2)
    z = mean_diff / se_diff
    assert abs(z) < 1.96


def test_q3_paired():
    a, b = make_pair(both=130, a_only=14, b_only=6, neither=50)  # 72% vs 68%
    # check that mean(a) is 0.72 and mean(b) is 0.68
    # paired SE should be smaller than the unpaired SE from the previous test

    mean_a, se_a = mean_and_se(a)
    mean_b, se_b = mean_and_se(b)
    assert mean_a == pytest.approx(0.72)
    assert mean_b == pytest.approx(0.68)

    se_unpaired = math.sqrt(se_a**2 + se_b**2)

    mean_paired, se_paired = paired_difference(a, b)

    assert se_paired < se_unpaired
    assert mean_paired == pytest.approx(0.04)

    z_paired = mean_paired / se_paired
    assert abs(z_paired) < 1.96


def test_mcnemar_matches_scipy():
    a, b = make_pair(both=130, a_only=14, b_only=6, neither=50)
    expected = stats.binomtest(14, 20, 0.5).pvalue
    assert mcnemar(a, b) == pytest.approx(expected)


def test_mcnemar_lopsided_disagreements_significant():
    # Same 72% vs 68% as the Q3 example, but all 8 disagreements favor A
    a, b = make_pair(both=136, a_only=8, b_only=0, neither=56)
    mean_a, _ = mean_and_se(a)
    mean_b, _ = mean_and_se(b)

    assert mean_a == pytest.approx(0.72)
    assert mean_b == pytest.approx(0.68)
    assert mcnemar(a, b) == pytest.approx(stats.binomtest(8, 8, 0.5).pvalue)
    assert mcnemar(a, b) < 0.05
