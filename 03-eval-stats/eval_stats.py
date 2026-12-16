import math
import statistics


def mean_and_se(results):
    """results: list of 0/1 per question. Return (accuracy, standard error)."""
    mean = statistics.mean(results)
    se = math.sqrt(mean * (1 - mean) / len(results))
    return (mean, se)


def normal_ci(results, z=1.96):
    """95% interval: p ± z·se."""
    (mean, se) = mean_and_se(results)
    low = mean - z * se
    high = mean + z * se
    return (low, high)


def wilson_ci(results, z=1.96):
    """Wilson interval for results and z. Better for small n or p near 0 or 1."""
    # center = (p + z²/2n) / (1 + z²/n)
    # half   = z / (1 + z²/n) * sqrt(p(1-p)/n + z²/4n²)
    k = sum(results)
    n = len(results)
    p = k / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (center - half, center + half)


def paired_difference(a, b):
    """a, b: 0/1 results for two models on the SAME questions.
    Return (mean difference, standard error) from per-question differences d_i = a_i - b_i."""
    # se = sample std of d / sqrt(n)
    d = [ai - bi for ai, bi in zip(a, b)]
    # did not reuse mean_and_se(d) because that function only works for a 0/1 variable
    mean = statistics.mean(d)
    se = statistics.stdev(d) / math.sqrt(len(d))
    return (mean, se)


def mcnemar(a, b):
    """Exact McNemar test. Only disagreements matter:
    Under 'no difference', n01 ~ Binomial(n01 + n10, 0.5). Return the two-sided p-value."""

    # a right and b wrong
    n01 = sum(1 for ai, bi in zip(a, b) if ai == 1 and bi == 0)

    # a wrong and b right
    n10 = sum(1 for ai, bi in zip(a, b) if ai == 0 and bi == 1)

    # number of total disagreements
    m = n01 + n10

    if m == 0:
        return 1.0

    # smaller count of the disagreements
    k = min(n01, n10)

    total = 0
    for i in range(k + 1):
        total += math.comb(m, i)

    tail = total / 2**m

    return min(1.0, 2 * tail)
