"""Statistics of the paper. Two approaches are compared by the difference of their means over the runs, with a 95 %
t confidence interval (of the paired differences for matched runs, else Welch's), and, for matched runs, by how many
runs of the first approach are better. The intervals are pointwise. For the appendix also exact tests: the
signed-rank test for matched runs (smallest two-sided p with five pairs: 0.0625), else the Mann-Whitney U test with the
Vargha-Delaney A12. In closed loop, a run's driving score is its mean over the 44 routes, so a run is one observation;
the Wilcoxon signed-rank test over the routes (per_route) is supplementary. Used by openloop_table.py and
closedloop_table.py."""
import re
from itertools import product

import numpy as np
from scipy.stats import permutation_test, rankdata, t as student, ttest_ind, wilcoxon

RUNS = 5                    # runs per approach; only complete approaches are compared (the original model: 4 or more)
MATCHED = {('LGR', 'E2ERep'), ('RGR', 'RandomRep'), ('E2ERep', 'RandPert')}   # run k of both changes the same weights


def base(key):
    """Approach of a key, without the suffix of the training loss (-V: L_VAD, -U: L_UniAD)."""
    return re.sub(r'-[VU]$', '', key)


def matched(a, b):
    """Whether run k of a and run k of b are a pair, by design and not by result: they change the same weights (RQ1,
    RandPert), or they are the same approach under the two objectives (RQ3: the same weights and, for the gradient
    approaches, the same seed and so the same order of the training inputs). RQ2 compares which weights change, so
    its runs differ in the weights and are not paired."""
    return a != b and (base(a) == base(b) or (base(a), base(b)) in MATCHED)


def a12(x, y):
    """Vargha-Delaney A12: probability that a value of x is larger than one of y (ties count half)."""
    return sum((a > b) + 0.5 * (a == b) for a in x for b in y) / (len(x) * len(y))


def mann_whitney(x, y):
    """Two-sided exact Mann-Whitney U test: all re-labellings of the runs are enumerated, so ties are handled."""
    u = lambda a, b, axis=-1: (np.sign(np.expand_dims(a, -1) - np.expand_dims(b, -2)) + 1).sum((-1, -2)) / 2  # noqa: E731
    return float(permutation_test((x, y), u, permutation_type='independent', alternative='two-sided',
                                  n_resamples=np.inf, vectorized=True).pvalue)


def signed_rank(d):
    """Two-sided exact Wilcoxon signed-rank test of paired differences (zeros dropped, ties by mean ranks): all signs
    are enumerated."""
    d = np.asarray([v for v in d if v != 0], float)
    if not len(d):
        return 1.0
    r = rankdata(np.abs(d))
    w = abs(float((np.sign(d) * r).sum()))
    return float(np.mean([abs(np.dot(s, r)) >= w - 1e-9 for s in product((-1, 1), repeat=len(d))]))


def compare(a, b, x, y, higher_is_better):
    """Approach a against b; x and y: {run number: value}. None unless both are complete."""
    if len(x) < RUNS or len(y) < (RUNS - 1 if b == 'Original' else RUNS):
        return None
    if matched(a, b):
        if set(x) != set(y):
            raise ValueError(f'{a} vs {b}: runs {sorted(x)} and {sorted(y)} do not match')
        d = np.array([x[k] - y[k] for k in sorted(x)], float)
        half = float(student.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5)
        return {'diff': float(d.mean()), 'low': float(d.mean()) - half, 'high': float(d.mean()) + half, 'paired': True,
                'better': int(((d > 0) if higher_is_better else (d < 0)).sum()), 'runs': [len(d), len(d)],
                'p': signed_rank(d)}
    x, y = np.array(list(x.values()), float), np.array(list(y.values()), float)
    ci = ttest_ind(x, y, equal_var=False).confidence_interval(0.95)
    return {'diff': float(x.mean() - y.mean()), 'low': float(ci.low), 'high': float(ci.high), 'paired': False,
            'runs': [len(x), len(y)], 'p': mann_whitney(x, y), 'A12': a12(x, y)}


def describe(name, t):
    """One line of text of a compare() result."""
    return (f"{name:45s} {t['diff']:+.4f} [{t['low']:+.4f}, {t['high']:+.4f}]"
            + (f", better in {t['better']}/{t['runs'][0]} matched runs, p = {t['p']:.4f}" if t['paired']
               else f", p = {t['p']:.4f}, A12 = {t['A12']:.2f}"))


def cells(t, digits):
    """LaTeX cells of a compare() result: difference, interval, matched runs in which the left approach is better (k/5)
    or, for independent runs, A12, and p of the exact test."""
    if t is None:
        return ['--', '', '', '']
    num = lambda v: f'{v:+.{digits}f}'.replace('-', '$-$').replace('+', '$+$')  # noqa: E731
    return [num(t['diff']), f"[{num(t['low'])}, {num(t['high'])}]",
            f"{t['better']}/{t['runs'][0]}" if t['paired'] else f"{t['A12']:.2f}", f"{t['p'] + 1e-9:.3f}"]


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
