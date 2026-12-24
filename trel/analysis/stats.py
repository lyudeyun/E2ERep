"""Statistics of the paper, as in ContrRep (GECCO 2024): the two-sided Mann-Whitney U test at alpha = 0.05 over
the runs of two approaches (unpaired), then the Vargha-Delaney A12 with Kitchenham et al.'s (2017) categories;
per route, in closed loop, the Wilcoxon signed-rank test. Used by openloop_table.py and closedloop_table.py."""
from math import comb

import numpy as np
from scipy.stats import permutation_test, wilcoxon

ALPHA = 0.05
STRENGTHS = ['negligible', 'small', 'medium', 'large']


def a12(x, y):
    """Vargha-Delaney A12: probability that a value of x is larger than one of y (ties count half)."""
    return sum((a > b) + 0.5 * (a == b) for a in x for b in y) / (len(x) * len(y))


def a12_category(a):
    """Kitchenham et al.'s strength of an A12 value, by its distance from 0.5 (as in ContrRep, GECCO 2024)."""
    d = abs(a - 0.5)
    return 'negligible' if d < 0.056 else 'small' if d < 0.138 else 'medium' if d < 0.214 else 'large'


def mann_whitney(x, y):
    """Two-sided exact Mann-Whitney U test: all re-labellings of the runs are enumerated, so ties are handled."""
    u = lambda a, b, axis=-1: (np.sign(np.expand_dims(a, -1) - np.expand_dims(b, -2)) + 1).sum((-1, -2)) / 2  # noqa: E731
    return float(permutation_test((x, y), u, permutation_type='independent', alternative='two-sided',
                                  n_resamples=np.inf, vectorized=True).pvalue)


def testable(n, m):
    """Whether n against m runs can be significant at all: the smallest two-sided p of the exact test is
    2 / C(n + m, n), e.g. 0.008 for 5 against 5 and 0.036 for 5 against 3, but 0.095 for 5 against 2."""
    return min(n, m) > 0 and 2 / comb(n + m, n) < ALPHA


def compare(x, y):
    """Mann-Whitney U, A12 and, if significant, its strength, of the runs x against the runs y."""
    p, eff = mann_whitney(x, y), a12(x, y)
    return {'p': p, 'A12': eff, 'strength': a12_category(eff) if p < ALPHA else None}


def per_route(x, y):
    """Wilcoxon signed-rank test (two-sided; routes with equal values dropped) of per-route values x against y,
    with the numbers of routes on which x is higher, lower and equal."""
    d = np.asarray(x, float) - np.asarray(y, float)
    p = float(wilcoxon(x, y).pvalue) if np.any(d != 0) else 1.0
    return {'p': p, 'higher': int((d > 0).sum()), 'lower': int((d < 0).sum()), 'equal': int((d == 0).sum())}


def holm(p):
    """Holm-corrected p-values of a family of tests, {name: p} -> {name: corrected p}."""
    out, worst = {}, 0.0
    for i, (name, q) in enumerate(sorted(p.items(), key=lambda x: x[1])):
        worst = max(worst, min(1.0, (len(p) - i) * q))
        out[name] = worst
    return out


def test_mark(test, higher_is_better):
    """GECCO 2024 (ContrRep) notation: equiv if not significant; otherwise one to four check marks if the left
    approach is better (cross marks if worse), for a negligible, small, medium or large A12."""
    if test is None:
        return '--'
    if test['strength'] is None:
        return '$\\equiv$'
    better = (test['A12'] > 0.5) == higher_is_better
    return ('\\ding{51}' if better else '\\ding{55}') * (STRENGTHS.index(test['strength']) + 1)


SHADES = (10, 65)           # cell shade (% of the colour) for the smallest and for the largest distance in the column


def rel_change(value, ref):
    """Distance of a cell from the original model's value ref, relative to ref, so that the two models, whose values
    differ in scale (e.g. 264 and 1,705 colliding repair inputs), share one colour scale; for a column of changes
    in % (ref 0), the change itself, as a share."""
    return abs(value - ref) / abs(ref) if ref else abs(value - ref) / 100.0


def shade(value, ref, scale, higher_is_better):
    """LaTeX prefix of a results cell: green (\\tbBetter) if value is better than the original model's ref, red
    (\\tbWorse) if worse, with a shade in proportion to rel_change(value, ref) relative to scale, the largest one in
    the column over both models; '' if equal."""
    if value == ref or not scale:
        return ''
    level = round(SHADES[0] + (SHADES[1] - SHADES[0]) * min(1.0, rel_change(value, ref) / scale))
    return f"\\{'tbBetter' if (value > ref) == higher_is_better else 'tbWorse'}{{{level}}} "
