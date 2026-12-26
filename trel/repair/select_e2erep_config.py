"""Choose E2ERep's configuration for this article on the model-selection split.

The 18 configurations of the conference version for VAD or UniAD (--model; fault localisation FL_naive
or FL_adv x fitness ER, ERC or CA x weight percentage Low, Med or High), each run --runs times with
scripts/run_experiment.py on the repair split (DE returns its best individual on the repair split, as in
the conference version) and without any evaluation on the test data (--skip-eval); each run's returned
model is then scored on the selection split.
The configurations are compared on the two open-loop metrics of the selection split separately, as
the conference version compares them: the mean L2 error at 3 s and #colls, the inputs that collide
within 3 s. Differences are judged by the effect size alone, Cohen's d with Cohen's thresholds
(mytools/stats/calculate_cohensd.py); a negligible effect (|d| < 0.2) counts as a tie.
  1. Per metric and factor (FL, fitness, wr), the levels are compared pairwise by the paired Cohen's d
     over the configurations that agree in the other two factors (each the mean of its runs).
  2. Collisions first, as fit_ERC weights them: per factor, the levels that no other level beats on
     #colls remain, and of these the ones that no other remaining level beats on the L2 error.
  3. Of the remaining configurations, the one with the fewest #colls (mean of the runs) wins; a
     negligible difference (Cohen's d of the runs) counts as a tie, broken by the L2 error.

  python trel/repair/select_e2erep_config.py --runs 10 --jobs 3     # run, then summarise
  python trel/repair/select_e2erep_config.py --model UniAD --runs 10 --jobs 3
  python trel/repair/select_e2erep_config.py --summarise-only       # rescore the saved runs
  python trel/repair/select_e2erep_config.py --report-only          # tests, choice, paper figures
Writes <out>/selection.json with every run's selection fit_ERC and its two parts (the sum of L2@3s and
#colls), the tests and the chosen configuration, and the paper's figures and table (--paper).
"""
import argparse
import glob
import itertools
import json
import os
import statistics as st
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'Bench2DriveZoo'), str(REPO / 'mytools' / 'stats')]
# the statistics of the conference version: Cohen's d and its magnitude
from calculate_cohensd import cohens_d, effect_magnitude  # noqa: E402

INFOS = 'Bench2DriveZoo/data/infos'
REPAIR_PKL = f'{INFOS}/b2d_infos_full_repair_132clips.pkl'
# Per model: the original model's baselines of the repair and selection splits (UniAD: run_experiment.py
# reads the repair baseline's _vadRule.json; the selection split is scored on the vadRule JSON), its
# checkpoint, and the number of repaired weights of each weight percentage wr of the conference version:
# 0.005 %, 0.01 %, 0.02 % of VAD's 524,288 target weights and 0.01 %, 0.02 %, 0.04 % of UniAD's 65,536.
MODELS = {
    'VAD': {'name': 'VAD_base', 'ckpt': 'Bench2DriveZoo/ckpts/vad_b2d_base.pth',
            'repair_json': 'baseline/VAD/b2d_full/vad_base_baseline_b2d_infos_full_repair_132clips.json',
            'select_json': 'baseline/VAD/b2d_full/vad_base_baseline_b2d_infos_full_selection_44clips.json',
            'weights': {'Low': 26, 'Med': 52, 'High': 105}, 'out': 'e2erep_config_selection', 'suffix': ''},
    'UniAD': {'name': 'UniAD_base', 'ckpt': 'Bench2DriveZoo/ckpts/uniad_base_b2d.pth',
              'repair_json': 'baseline/UniAD/b2d_full/uniad_base_baseline_b2d_infos_full_repair_132clips.json',
              'select_json': 'baseline/UniAD/b2d_full/uniad_base_baseline_b2d_infos_full_selection_44clips_vadRule.json',
              'weights': {'Low': 7, 'Med': 13, 'High': 26}, 'out': 'e2erep_config_selection_uniad', 'suffix': '_uniad'},
}
FL = {'naive': 'semSegRep', 'adv': 'Arachne_v2'}         # FL_naive, FL_adv of the conference version
FITNESS = ('ER', 'ERC', 'CA')
WEIGHTS = ('Low', 'Med', 'High')
METRICS = ('L2', 'colls')
PAPER = REPO / 'ISSRE_2026_TRel_FT'


def configs():
    return [{'fl': fl, 'fitness': f, 'wr': wr} for fl, f, wr in itertools.product(FL, FITNESS, WEIGHTS)]


def name(c):
    return f"FL{c['fl']}_{c['fitness']}_{c['wr']}"


def run(model, c, out, runs, threads, seed=None):
    m = MODELS[model]
    log = out / f'{name(c)}.log'
    cmd = [sys.executable, 'scripts/run_experiment.py', '--model-type', model, '--model-name', m['name'],
           '--rep-method', FL[c['fl']], '--search-algo', 'DE', '--fitness', c['fitness'],
           '--repair-num-weights', str(m['weights'][c['wr']]), '--repair-particles-multiplier', '2',
           '--repair-num-iterations', '50', '--repair-early-stop-patience', '5',
           '--repair-alpha', '0.5', '--time-horizon', '3',
           '--repair-dataset', REPAIR_PKL, '--baseline-json', m['repair_json'],
           '--eval-dataset', f'{INFOS}/b2d_infos_val.pkl', '--skip-eval',
           '--num-runs', str(runs), '--exp-dir', str(out / name(c)), '--eval-cuda-device', '0']
    if seed is not None:
        cmd += ['--repair-seed', str(seed)]
    # parallel jobs: cap the CPU threads of each, or they spin against each other
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    with open(log, 'w') as f:
        rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    print(f'{name(c)}: exit {rc}', flush=True)
    return rc


def summarise(model, out):
    import torch
    from repair_common.ckpt_patch import materialized
    from repair_common import frame_cache as fc
    evaluate, load = {'VAD': (fc.evaluate_vad_planner, fc.load_vad_decoder),
                      'UniAD': (fc.evaluate_uniad_planner, fc.load_uniad_decoder)}[model]
    select_json = REPO / MODELS[model]['select_json']
    records = json.load(open(select_json))
    valid = [i for i, r in enumerate(records) if r.get('fut_valid_flag')]

    def fit_erc(state, parts=None):
        rec = evaluate(load(state, 'cuda:0'), records, fc.occ_pack_path(select_json), 'cuda:0')
        l2 = sum(rec[i]['plan_L2_3s'] for i in valid)
        colls = sum(rec[i]['plan_obj_box_col_3s'] > 0 for i in valid)
        if parts is not None:
            parts['sum_l2'].append(l2)
            parts['colls'].append(colls)
        return l2 + 10.0 * colls

    base = torch.load(REPO / MODELS[model]['ckpt'], map_location='cpu')['state_dict']
    orig = {'sum_l2': [], 'colls': []}
    result = {'original': fit_erc(base, orig), 'original_sum_l2': orig['sum_l2'][0],
              'original_colls': orig['colls'][0], 'configs': {}}
    for c in configs():
        vals, parts = [], {'sum_l2': [], 'colls': []}
        for patch in sorted(glob.glob(str(out / name(c) / '*/repair/repair_output/*.patch.pt'))):
            with materialized(patch) as ckpt:
                s = torch.load(ckpt, map_location='cpu')
            vals.append(fit_erc(s.get('state_dict', s), parts))
        result['configs'][name(c)] = {**c, 'runs': len(vals), 'select_fit_erc': vals,
                                      'select_sum_l2': parts['sum_l2'], 'select_colls': parts['colls'],
                                      'mean': st.mean(vals) if vals else None,
                                      'sd': st.stdev(vals) if len(vals) > 1 else None}
        if vals:
            print(f"{name(c):22s} {len(vals)} runs, selection fit_ERC {st.mean(vals):.1f}"
                  + (f" +- {st.stdev(vals):.1f}" if len(vals) > 1 else ''), flush=True)
    result['select_frames'] = len(valid)
    result['model'] = model
    return result


def runs_of(result):
    """Per configuration and metric, the values of its runs: mean L2 error at 3 s (m) and #colls."""
    n = result['select_frames']
    return {k: {'L2': np.array(v['select_sum_l2']) / n, 'colls': np.array(v['select_colls'], float)}
            for k, v in result['configs'].items() if v['runs']}


def analyse(result):
    """Steps 1-3 of the module docstring; stores the comparisons and the choice in result."""
    runs = runs_of(result)
    mean = {k: {m: float(v[m].mean()) for m in METRICS} for k, v in runs.items()}
    tests, keep, best = [], {}, {}
    for key, levels in (('fl', list(FL)), ('fitness', list(FITNESS)), ('wr', list(WEIGHTS))):
        best[key] = {}
        for m in METRICS:
            # configs() is a fixed product, so the vectors of two levels are paired by the other factors
            vec = {lv: np.array([mean[name(c)][m] for c in configs() if c[key] == lv]) for lv in levels}
            beaten = set()
            for a, b in itertools.combinations(levels, 2):
                d = float(cohens_d(vec[a], vec[b], paired=True))
                if effect_magnitude(d) != 'negligible':
                    beaten.add(a if d > 0 else b)              # lower is better for both metrics
                tests.append({'factor': key, 'metric': m, 'a': a, 'b': b, 'mean_a': float(vec[a].mean()),
                              'mean_b': float(vec[b].mean()), 'pairs': len(vec[a]), 'd': d})
            best[key][m] = [lv for lv in levels if lv not in beaten]
        # collisions first: unbeaten on #colls, then unbeaten on L2 among those
        first = best[key]['colls']
        pairs = {(t['a'], t['b']): t['d'] for t in tests if t['factor'] == key and t['metric'] == 'L2'}
        beaten_l2 = {(a if d > 0 else b) for (a, b), d in pairs.items()
                     if a in first and b in first and effect_magnitude(d) != 'negligible'}
        keep[key] = [lv for lv in first if lv not in beaten_l2]
    cands = [name(dict(zip(('fl', 'fitness', 'wr'), c))) for c in itertools.product(keep['fl'], keep['fitness'], keep['wr'])]
    duel = {(a, b): {m: {'d': float(cohens_d(runs[a][m], runs[b][m])), 'mean_a': mean[a][m], 'mean_b': mean[b][m]}
                     for m in METRICS} for a, b in itertools.combinations(cands, 2)}

    def better(a, b, m):
        d = duel[a, b][m]['d'] if (a, b) in duel else -duel[b, a][m]['d']
        return d < 0 and effect_magnitude(d) != 'negligible'

    chosen = cands[0]
    for k in cands[1:]:                                   # fewest collisions; negligible -> lower L2
        if better(k, chosen, 'colls') or (not better(chosen, k, 'colls') and mean[k]['L2'] < mean[chosen]['L2']):
            chosen = k
    result.update({'tests': tests, 'best_levels': best, 'kept_levels': keep, 'candidates': cands,
                   'candidate_tests': [{'a': a, 'b': b, **{m: t[m] for m in METRICS}} for (a, b), t in duel.items()],
                   'chosen': chosen, 'mean_metrics': mean})
    return result


def report(result):
    for k, v in result['mean_metrics'].items():
        print(f"{k:18s} L2 {v['L2']:.4f}  #colls {v['colls']:6.1f}")
    n = result['select_frames']
    print(f"original: L2 {result['original_sum_l2'] / n:.4f}  #colls {result['original_colls']}")
    for t in result['tests']:
        mag = effect_magnitude(t['d'])
        verdict = 'tie (negligible)' if mag == 'negligible' else f"{t['a'] if t['d'] < 0 else t['b']} better ({mag})"
        print(f"{t['factor']:7s} {t['metric']:5s} {t['a']} vs {t['b']}: {t['mean_a']:.4f} vs {t['mean_b']:.4f}, "
              f"d={t['d']:+.2f} -> {verdict}")
    print('kept levels:', result['kept_levels'])
    for t in result['candidate_tests']:
        print(f"{t['a']} vs {t['b']}: " + ', '.join(f"{m} {t[m]['mean_a']:.4f}/{t[m]['mean_b']:.4f} d={t[m]['d']:+.2f}" for m in METRICS))
    print('chosen:', result['chosen'])


def paper_figures(result, fig_dir, suffix='_vad'):
    """Box plots of the 18 configurations, in the style of the conference version's figures."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    runs, n = runs_of(result), result['select_frames']
    order = [name({'fl': fl, 'fitness': f, 'wr': w}) for fl in FL for f in FITNESS for w in WEIGHTS]
    colors = {'Low': '#66c2a5', 'Med': '#fc8d62', 'High': '#8da0cb'}
    fit_tex = {'ER': 'fit_{ER}', 'ERC': 'fit_{ERC}', 'CA': 'fit_{CA}'}
    plt.rcParams.update({'font.size': 14, 'pdf.fonttype': 42})   # single column: ~7 pt at \columnwidth
    orig = {'L2': result['original_sum_l2'] / n, 'colls': result['original_colls']}
    label = {'L2': (r'$\mu_{\mathtt{L2\_Err}}$', r'$\mu_{\mathtt{L2\_Err}}(M_{\mathrm{orig}}, D_{\mathrm{sel}})$ = ' + f"{orig['L2']:.4f}"),
             'colls': (r'$\#\mathtt{colls}$', r'$\#\mathtt{colls}(M_{\mathrm{orig}}, D_{\mathrm{sel}})$ = ' + f"{orig['colls']:.0f}")}

    def bracket(ax, x0, x1, y, text, color, lw):
        tr = ax.get_xaxis_transform()
        ax.plot([x0, x0, x1, x1], [y - 0.02, y, y, y - 0.02], transform=tr, color=color, lw=lw, clip_on=False)
        ax.text((x0 + x1) / 2, y + 0.01, text, transform=tr, ha='center', va='bottom', color=color, clip_on=False)

    paths = []
    for m in METRICS:
        fig, ax = plt.subplots(figsize=(7, 3.3))
        ax.set_position([0.1, 0.12, 0.88, 0.6])
        bp = ax.boxplot([runs[k][m] for k in order], tick_labels=[''] * len(order), patch_artist=True, showfliers=False)
        ax.axhline(orig[m], color='red', ls='--', lw=1.5, label=label[m][1])
        ax.set_ylabel(label[m][0])
        ax.tick_params(axis='x', length=0)
        for patch, k in zip(bp['boxes'], order):
            patch.set(facecolor=colors[result['configs'][k]['wr']], alpha=0.85, edgecolor='#333333', linewidth=1.2)
        for med in bp['medians']:
            med.set(color='#333333', linewidth=1.5)
        for i, fl in enumerate(FL):
            bracket(ax, 9 * i + 1, 9 * i + 9, 1.25, f'$FL_{{{fl}}}$', '#333333', 1.4)
            for j, f in enumerate(FITNESS):
                bracket(ax, 9 * i + 3 * j + 1, 9 * i + 3 * j + 3, 1.03, f'${fit_tex[f]}$', '#666666', 1.1)
        ax.axvline(9.5, color='#dddddd', lw=1.0, zorder=0)
        handles = ax.get_legend_handles_labels()[0] + [Patch(facecolor=c, edgecolor='#333333', label=w) for w, c in colors.items()]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.1), ncol=4, frameon=True,
                   fontsize=12, columnspacing=1.0, handlelength=1.5, handletextpad=0.5)
        path = Path(fig_dir) / f'selection_{m.lower()}{suffix}.pdf'
        fig.savefig(path, bbox_inches='tight', pad_inches=0.02)
        plt.close(fig)
        paths.append(path)
    return paths


def paper_table(result, path):
    """Pairwise comparison of the levels of each factor, in the format of the conference version's
    tables: the cell of row a and column b says whether a is better or worse than b, and by how much (Cohen's d)."""
    sym = {('negligible', True): '\\cohensdNegligibleBetter', ('negligible', False): '\\cohensdNegligibleWorse',
           ('small', True): '\\cohensdSmallBetter', ('medium', True): '\\cohensdMediumBetter',
           ('large', True): '\\cohensdLargeBetter', ('small', False): '\\cohensdSmallWorse',
           ('medium', False): '\\cohensdMediumWorse', ('large', False): '\\cohensdLargeWorse'}
    tex = {'fl': {'naive': '\\baselineFL', 'adv': '\\ourFL'},
           'fitness': {'ER': '\\fitnessConOne', 'ERC': '\\fitnessConTwo', 'CA': '\\fitnessDisc'},
           'wr': {'Low': '\\selWeightsPercLow', 'Med': '\\selWeightsPercMedium', 'High': '\\selWeightsPercHigh'}}
    caption = {'fl': 'Fault localisation', 'fitness': 'Fitness function', 'wr': 'Weight percentage'}
    lines = ['% generated by trel/repair/select_e2erep_config.py --report-only']
    for key, levels in (('fl', list(FL)), ('fitness', list(FITNESS)), ('wr', list(WEIGHTS))):
        t = {(r['metric'], r['a'], r['b']): r for r in result['tests'] if r['factor'] == key}

        def cell(m, a, b):
            if a == b:
                return '\\same'
            r = t.get((m, a, b)) or t[(m, b, a)]
            d = r['d'] if (m, a, b) in t else -r['d']             # d of a minus b
            return sym[effect_magnitude(d), d < 0]
        cols = ' '.join(tex[key][lv] for lv in levels)
        # one scale for the three, so that they fit side by side with the same font size
        lines += [f'\\subfloat[{caption[key]}]{{\\scalebox{{\\selectionTableScale}}{{%',
                  '\\begin{tabular}{l ' + ' '.join(['c' * len(levels)] * 2) + '}', '\\toprule',
                  f'& \\multicolumn{{{len(levels)}}}{{c}}{{\\meanLTwoerror}} & \\multicolumn{{{len(levels)}}}{{c}}{{\\numCollisions}} \\\\',
                  f'\\cmidrule(lr){{2-{len(levels) + 1}}}\\cmidrule(lr){{{len(levels) + 2}-{2 * len(levels) + 1}}}',
                  '& ' + ' & '.join([tex[key][lv] for lv in levels] * 2) + ' \\\\', '\\midrule']
        for a in levels:
            row = [('\\tbBest ' if a in result['best_levels'][key][m] else '') + cell(m, a, b) for m in METRICS for b in levels]
            lines.append(tex[key][a] + ' & ' + ' & '.join(row) + ' \\\\')
        lines += ['\\bottomrule', '\\end{tabular}}}', '\\hfill' if key != 'wr' else '']
    Path(path).write_text('\n'.join(lines) + '\n')
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', choices=tuple(MODELS), default='VAD')
    ap.add_argument('--runs', type=int, default=10)
    ap.add_argument('--repair-seed', type=int, default=None,
                    help='seed of the first run of the first configuration; the following runs, then those of the next '
                         'configurations, count up from it (default: unseeded, as in the paper)')
    ap.add_argument('--jobs', type=int, default=3, help='configurations run at the same time (not timed)')
    ap.add_argument('--threads', type=int, default=8, help='CPU threads of each job')
    ap.add_argument('--out', help='default: trel/results/openloop/e2erep_config_selection[_uniad]')
    ap.add_argument('--summarise-only', action='store_true', help='rescore the saved runs, then choose')
    ap.add_argument('--report-only', action='store_true', help='only choose, from the scores in selection.json')
    ap.add_argument('--paper', default=str(PAPER), help="paper directory for figures/ and tables/ ('' for none)")
    args = ap.parse_args()
    m = MODELS[args.model]
    out = Path(args.out or REPO / 'trel/results/openloop' / m['out'])
    out.mkdir(parents=True, exist_ok=True)
    if not (args.summarise_only or args.report_only):
        with ThreadPoolExecutor(args.jobs) as pool:
            # every configuration has its own seeds, so that their runs are independent
            seeds = [None if args.repair_seed is None else args.repair_seed + i * args.runs for i in range(len(configs()))]
            list(pool.map(lambda c, seed: run(args.model, c, out, args.runs, args.threads, seed), configs(), seeds))
    result = json.loads((out / 'selection.json').read_text()) if args.report_only else summarise(args.model, out)
    if 'select_frames' not in result:                    # selection.json written before it was stored
        result['select_frames'] = sum(bool(r.get('fut_valid_flag')) for r in json.load(open(REPO / m['select_json'])))
    wrong = {name(c): n for c in configs() if (n := result['configs'].get(name(c), {}).get('runs', 0)) != args.runs}
    if wrong:
        sys.exit(f'expected {args.runs} runs of each configuration, found: {wrong}')
    analyse(result)
    (out / 'selection.json').write_text(json.dumps(result, indent=1))
    report(result)
    if args.paper:
        (Path(args.paper) / 'figures').mkdir(exist_ok=True)
        print('wrote', *paper_figures(result, Path(args.paper) / 'figures', m['suffix'] or '_vad'),
              paper_table(result, Path(args.paper) / f"tables/selection_tests{m['suffix'] or '_vad'}.tex"))


if __name__ == '__main__':
    os.environ.setdefault('PYTHONPATH', f'{REPO / "Bench2DriveZoo"}:{REPO}')
    main()
