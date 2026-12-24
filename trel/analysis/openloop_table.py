"""Open-loop results of the repair runs: the table of the paper (tab:openloop) and its tests.

Every run is scored from its saved patch with the same code (repair_common.frame_cache.
evaluate_vad_planner / evaluate_uniad_planner on the cached decoder inputs), on the repair split and on the test frames, so
E2ERep and the gradient techniques are measured identically:
  repair split  change of fit_ERC (sum of L2@3s + 10 x #colls), change of the model's training loss (L_VAD or
                L_UniAD, on the frames and perception outputs that its gradient-based repair uses,
                trel.repair.cache.load_frames), mean L2 error at 3 s (m)
                and #colls (inputs whose plan collides within 3 s); and, not in the table, the change of the
                parts of both objectives (fit_ERC: L2 sum and collision term; L_VAD: imitation, collision,
                lane-boundary and lane-direction terms; L_UniAD: imitation and collision terms; Section sec:why);
  test          mean L2 error at 1/2/3 s (m), collision rate at 1/2/3 s (%) (not in the table), #colls,
                and, with the categories
                of the conference version (split adv, thresholds mean +- 0.5 std of the original
                model's L2@3s on the test frames, kept fixed): Repaired, the negative inputs of the original
                model that are no longer negative; Broken, its other inputs (positive or neutral) that become negative.
The table has one block per objective: fit_ERC / L_ERC and the training loss of the model, L_VAD or
L_UniAD (a technique shows -- until it has --min-runs finished runs).
Tests on the test frames (L2 error at 3 s and #colls, the metrics of the conference version; in the table also the
driving score in closed loop, from closedloop_table.py), under each objective each technique
against E2ERep, LGR against RGR, RGR against RandomRep and LoRA-R against LGR, each technique with itself
across the objectives, and E2ERep against the control RandPert (random changes of the weights E2ERep localised, as
large per layer as its changes; trel/repair/techniques.randpert), which has no objective and stands in the columns
of fit_ERC, as in ContrRep (GECCO 2024): the two-sided Mann-Whitney U test at alpha = 0.05, exact (all
re-labellings of the runs enumerated, so ties are handled), and the Vargha-Delaney A12 with Kitchenham et al.'s
categories of its distance from 0.5 (negligible < 0.056, small < 0.138, medium < 0.214, large otherwise). All
comparisons are unpaired, also of runs that share their weights (run k of LGR repairs the weights that run k of
E2ERep localised, run k of RandomRep searches the random weights of run k of RGR).
Every technique is tested, DenseGR too: with mini-batches in a random order, its runs return different models
(the batch size is chosen on the selection dataset with the learning rate). The run folders may carry the batch
size (e.g. LGR_bs256_1). With the full batch DenseGR is deterministic: runs that return the same model count once,
so it has no standard deviation and no tests.

  python trel/analysis/openloop_table.py            # writes the files below and prints a summary
  python trel/analysis/openloop_table.py --model UniAD  # the same for UniAD, in files with the suffix _uniad
  python trel/analysis/openloop_table.py --tests-only   # tests and table from the saved summary, no evaluation
  python trel/analysis/openloop_table.py --only RandPert  # score only these approaches, keep the others' saved scores
  python trel/analysis/openloop_table.py --figures      # only box plots of the saved summary, in trel/figures (PDF)
The rows of the table end with the closed-loop columns (driving score, route completion, infraction penalty, success
rate), which closedloop_table.py stores in trel/results/closed_loop/closedloop_batch1_summary[_uniad].json; --
while an approach has no finished closed-loop run.
Outputs: trel/results/openloop/openloop_summary.json, ISSRE_2026_TRel_FT/tables/openloop_rows_{vad,uniad}.tex (tab:openloop)
and ISSRE_2026_TRel_FT/tables/openloop_tests_rows_{vad,uniad}.tex (tab:tests: the tests in the notation of ContrRep)
"""
import glob
import json
import re
import statistics as st
import numpy as np
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'Bench2DriveZoo')]

import torch  # noqa: E402

from repair_common.ckpt_patch import materialized  # noqa: E402
from repair_common.frame_cache import (evaluate_uniad_planner, evaluate_vad_planner, load_uniad_decoder,  # noqa: E402
                                       load_vad_decoder, occ_pack_path)
from trel.repair.cache import load_frames  # noqa: E402
from trel.repair.losses import training_loss  # noqa: E402
from trel.analysis.stats import compare, rel_change, shade, test_mark  # noqa: E402

RESULTS = REPO / 'trel/results/openloop'
# the folder of the paper, or trel/results/tables if it does not exist
TABLES = (REPO / 'ISSRE_2026_TRel_FT' if (REPO / 'ISSRE_2026_TRel_FT').is_dir() else REPO / 'trel/results') / 'tables'
CLOSED_LOOP = REPO / 'trel/results/closed_loop'
CLOSED_LOOP_COLUMNS = 4                 # DS, RC, IP, SR (closedloop_table.COLUMNS)
COLLISION_WEIGHT = 10.0

# blocks of the table, one per objective: (heading, [(key, label in the table, run folders)])
VAD_BLOCKS = [
    ('\\fitnessConTwo / \\lossConTwo', [
        ('E2ERep', '\\ourtool', 'e2erep_vad_base/VAD_base_REP_VAL_*_[0-9]'),
        ('RandomRep', 'RandomRep', 'randomrep_vad_base/VAD_base_REP_VAL_*_givenW_*_[0-9]'),
        ('LGR', 'LGR', 'lgr_vad_base/LGR*_[0-9]'),
        ('RGR', 'RGR', 'rgr_vad_base/RGR*_[0-9]'),
        ('LoRA-R', 'LoRA-R', 'lora_vad_base/LoRA-R*_[0-9]'),       # rank chosen on the selection dataset
        ('DenseGR', 'DenseGR', 'densegr_vad_base/DenseGR*_[0-9]')]),
    # RQ3: the training loss of VAD (fitness vad of E2ERep's DE, objective vad of trel/repair/training.py)
    ('\\lossVAD', [
        ('E2ERep-V', '\\ourtool', 'e2erep_vadloss_vad_base/VAD_base_REP_VAL_*_[0-9]'),
        ('RandomRep-V', 'RandomRep', 'randomrep_vadloss_vad_base/VAD_base_REP_VAL_*_givenW_*_[0-9]'),
        ('LGR-V', 'LGR', 'lgr_vadloss_vad_base/LGR_vad*_[0-9]'),
        ('RGR-V', 'RGR', 'rgr_vadloss_vad_base/RGR_vad*_[0-9]'),
        ('LoRA-R-V', 'LoRA-R', 'lora_vadloss_vad_base/LoRA-R*_vad*_[0-9]'),
        ('DenseGR-V', 'DenseGR', 'densegr_vadloss_vad_base/DenseGR_vad*_[0-9]')]),
]
UNIAD_BLOCKS = [
    ('\\fitnessConTwo / \\lossConTwo', [
        ('E2ERep', '\\ourtool', 'e2erep_uniad_base/UniAD_base_REP_VAL_*_[0-9]'),
        ('RandomRep', 'RandomRep', 'randomrep_uniad_base/UniAD_base_REP_VAL_*_givenW_*_[0-9]'),
        ('LGR', 'LGR', 'uniad/lgr_uniad_base/LGR*_[0-9]'),
        ('RGR', 'RGR', 'uniad/rgr_uniad_base/RGR*_[0-9]'),
        ('LoRA-R', 'LoRA-R', 'uniad/lora_uniad_base/LoRA-R*_[0-9]'),
        ('DenseGR', 'DenseGR', 'uniad/densegr_uniad_base/DenseGR*_[0-9]')]),
    ('\\lossUniAD', [
        ('E2ERep-U', '\\ourtool', 'e2erep_uniadloss_uniad_base/UniAD_base_REP_VAL_*_[0-9]'),
        ('RandomRep-U', 'RandomRep', 'randomrep_uniadloss_uniad_base/UniAD_base_REP_VAL_*_givenW_*_[0-9]'),
        ('LGR-U', 'LGR', 'uniad/lgr_uniadloss_uniad_base/LGR_uniad*_[0-9]'),
        ('RGR-U', 'RGR', 'uniad/rgr_uniadloss_uniad_base/RGR_uniad*_[0-9]'),
        ('LoRA-R-U', 'LoRA-R', 'uniad/lora_uniadloss_uniad_base/LoRA-R*_uniad*_[0-9]'),
        ('DenseGR-U', 'DenseGR', 'uniad/densegr_uniadloss_uniad_base/DenseGR_uniad*_[0-9]')]),
]
# per model: the original model's baselines and checkpoint, its evaluation, the blocks, the suffix of the outputs and
# the suffix and the macro of its training loss (the second block)
MODELS = {
    'VAD': {'repair': REPO / 'baseline/VAD/b2d_full/vad_base_baseline_b2d_infos_full_repair_132clips.json',
            'test': REPO / 'baseline/VAD/b2d_val/vad_base_baseline_b2d_infos_val.json',
            'checkpoint': REPO / 'Bench2DriveZoo/ckpts/vad_b2d_base.pth',
            'planner': evaluate_vad_planner, 'load': load_vad_decoder, 'blocks': VAD_BLOCKS, 'suffix': '',
            'loss_key': '-V', 'loss': '\\lossVAD', 'control': ('RandPert', 'RandPert', 'randpert_vad_base/RandPert_[0-9]')},
    'UniAD': {'repair': REPO / 'baseline/UniAD/b2d_full/uniad_base_baseline_b2d_infos_full_repair_132clips_vadRule.json',
              'test': REPO / 'baseline/UniAD/b2d_val/uniad_base_baseline_b2d_infos_val_vadRule.json',
              'checkpoint': REPO / 'Bench2DriveZoo/ckpts/uniad_base_b2d.pth',
              'planner': evaluate_uniad_planner, 'load': load_uniad_decoder, 'blocks': UNIAD_BLOCKS, 'suffix': '_uniad',
              'loss_key': '-U', 'loss': '\\lossUniAD',
              'control': ('RandPert', 'RandPert', 'uniad/randpert_uniad_base/RandPert_[0-9]')},
}


def table_blocks(model):
    """The row blocks of the results table, (heading, [(key, label, run folders)]): the blocks of the model, the
    row of whole-model fine-tuning with the training loss, only planned so far (--; its runs are not scored by
    evaluate(): FullFT also changes the perception, so it cannot be scored on the cached decoder inputs), and the
    random perturbation control, which has no objective."""
    blocks = [(f'Objective {heading}', list(block)) for heading, block in model['blocks']]
    blocks[1][1].append(('FullFT' + model['loss_key'], 'FullFT', None))
    return blocks + [('No objective (control)', [model['control']])]


TEST_KEYS = ['l2_3', 'tcol']       # the two metrics of the conference version: L2 error at 3 s and #colls
HIGHER_IS_BETTER = set()
KEYS = ['dfit', 'dloss', 'rl2', 'rcol', 'l2_1', 'l2_2', 'l2_3', 'col_1', 'col_2', 'col_3', 'tcol', 'repaired', 'broken']
SHOWN = [k for k in KEYS if k not in ('l2_1', 'l2_2', 'col_1', 'col_2', 'col_3')]  # columns: the conference metrics


def valid(records):
    return [i for i, r in enumerate(records) if r.get('fut_valid_flag')]


def scores(records, idx):
    """fit_ERC, colliding inputs and the test metrics of evaluated records over the frames idx."""
    l2_3 = [records[i]['plan_L2_3s'] for i in idx]
    col = [records[i]['plan_obj_box_col_3s'] > 0 for i in idx]
    mean = lambda k: sum(records[i][k] for i in idx) / len(idx)  # noqa: E731
    return {'fit': sum(l2_3) + COLLISION_WEIGHT * sum(col), 'rcol': sum(col),
            'l2_1': mean('plan_L2_1s'), 'l2_2': mean('plan_L2_2s'), 'l2_3': mean('plan_L2_3s'),
            'col_1': 100 * mean('plan_obj_box_col_1s'), 'col_2': 100 * mean('plan_obj_box_col_2s'),
            'col_3': 100 * mean('plan_obj_box_col_3s')}


def decoder(state_or_patch, device, load):
    if isinstance(state_or_patch, dict):
        return load(state_or_patch, device)
    with materialized(str(state_or_patch)) as ckpt:
        s = torch.load(ckpt, map_location='cpu')
    return load(s.get('state_dict', s), device)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', choices=list(MODELS), default='VAD')
    ap.add_argument('--results', default=str(RESULTS), help='folder with the run folders (default: %(default)s)')
    ap.add_argument('--device', default='cuda:0', help='cpu next to a running closed loop (default: %(default)s)')
    ap.add_argument('--min-runs', type=int, default=5,
                    help='a technique with fewer finished runs (still running) is shown as -- (default: %(default)s)')
    ap.add_argument('--tests-only', action='store_true',
                    help='read the scores from openloop_summary.json; only redo the tests and the table')
    ap.add_argument('--only', nargs='+', metavar='KEY',
                    help='score only these approaches (e.g. RandPert) and keep the saved scores of the others')
    ap.add_argument('--figures', nargs='?', const=str(REPO / 'trel/figures'), metavar='DIR',
                    help='only draw the box plots of the saved scores into DIR (default: trel/figures); no other output')
    args = ap.parse_args()
    results, model = Path(args.results), MODELS[args.model]
    summary_file = results / f"openloop_summary{model['suffix']}.json"
    if args.figures:
        for path in result_figures(json.loads(summary_file.read_text()), args.model, Path(args.figures)):
            print(path)
        return
    if args.tests_only:
        summary = json.loads(summary_file.read_text())
    elif args.only:
        summary = json.loads(summary_file.read_text())
        summary['techniques'].update(evaluate(results, args.min_runs, args.model, args.device, args.only)['techniques'])
    else:
        summary = evaluate(results, args.min_runs, args.model, args.device)
    report(summary, summary_file, model)


def result_figures(summary, model_name, fig_dir):
    """Box plots of the twelve approaches on the test dataset, in the style of the conference version's figures:
    one figure per metric (L2 error at 3 s, #colls), one dot per run, the original model as a dashed line."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    blocks = MODELS[model_name]['blocks']
    colors = ['#66c2a5', '#fc8d62', '#8da0cb', '#e78ac3', '#a6d854', '#ffd92f']
    objectives = [r'Objective $\mathit{ERC}$', r'Objective $\mathit{TL}$']     # as the subscripts of the paper
    metrics = {'l2_3': (r'$\mu_{\mathrm{L2\_Err}}$ (m)', r'$\mu_{\mathrm{L2\_Err}}(M_{\mathrm{orig}}, D_{\mathrm{test}})$ = %.3f', 'l2'),
               'tcol': ('#colls', r'#$\mathrm{colls}(M_{\mathrm{orig}}, D_{\mathrm{test}})$ = %d', 'colls')}
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams['font.size'] = 14                # single column: ~7 pt at \\columnwidth
    paths = []
    for key, (ylabel, orig_label, stem) in metrics.items():
        fig, ax = plt.subplots(figsize=(7, 3.3))
        names = []
        for b, (_, approaches) in enumerate(blocks):
            for i, (tech, _, _) in enumerate(approaches):
                x, values = b * len(approaches) + i + 1, [r[key] for r in summary['techniques'].get(tech, [])]
                names.append(approaches[i][0] if b == 0 else blocks[0][1][i][0])
                if len(values) > 1:
                    bp = ax.boxplot([values], positions=[x], widths=0.6, patch_artist=True, showfliers=False)
                    bp['boxes'][0].set(facecolor=colors[i], alpha=0.85, edgecolor='#333333', linewidth=1.2)
                    bp['medians'][0].set(color='#333333', linewidth=1.5)
                ax.plot([x] * len(values), values, 'o', color='#333333', ms=3, zorder=3)
            x0, x1, tr = b * len(approaches) + 0.7, (b + 1) * len(approaches) + 0.3, ax.get_xaxis_transform()
            ax.plot([x0, x0, x1, x1], [1.03, 1.05, 1.05, 1.03], transform=tr, color='#333333', lw=1.4, clip_on=False)
            ax.text((x0 + x1) / 2, 1.06, objectives[b], transform=tr, ha='center', va='bottom')
        ax.axhline(summary['original'][key], color='red', ls='--', lw=1.5, label=orig_label % summary['original'][key])
        ax.axvline(len(blocks[0][1]) + 0.5, color='#dddddd', lw=1.0, zorder=0)
        ax.set_xlim(0.4, len(names) + 0.6)
        ax.set_xticks(range(1, len(names) + 1), names, rotation=40, ha='right', rotation_mode='anchor', fontsize=13)
        ax.set_ylabel(ylabel)
        fig.legend(loc='upper center', bbox_to_anchor=(0.5, 1.14), frameon=True, fontsize=13)
        paths.append(fig_dir / f'openloop_{stem}_{model_name.lower()}.pdf')
        fig.savefig(paths[-1], bbox_inches='tight', pad_inches=0.02)
        plt.close(fig)
    return paths


def evaluate(results, min_runs, model_name, dev, only=None):
    """Scores of the original model and of every finished run (of the approaches `only`, if given) on the repair
    split and the test frames."""
    model = MODELS[model_name]
    planner, load = model['planner'], model['load']
    repair, repair_pack = json.load(open(model['repair'])), occ_pack_path(model['repair'])
    test, test_pack = json.load(open(model['test'])), occ_pack_path(model['test'])
    rv, tv = valid(repair), valid(test)
    orig_dec = decoder(torch.load(model['checkpoint'], map_location='cpu')['state_dict'], dev, load)
    rep0 = scores(planner(orig_dec, repair, repair_pack, dev), rv)
    loss_cache = load_frames(str(model['repair']), dev, model_name, dist=False)
    loss0 = training_loss(orig_dec, loss_cache)
    fit_loss = f'fit_{model_name.lower()}'
    test0 = planner(orig_dec, test, test_pack, dev)
    o = scores(test0, tv)
    l2_all = [test0[i]['plan_L2_3s'] for i in tv]
    mu, sd = st.mean(l2_all), st.pstdev(l2_all)

    def category(rec, i):                      # split adv of the conference version, original thresholds
        if rec[i]['plan_obj_box_col_3s'] > 0 or rec[i]['plan_L2_3s'] > mu + 0.5 * sd:
            return 'neg'
        return 'pos' if rec[i]['plan_L2_3s'] < mu - 0.5 * sd else 'neu'
    cat0 = {i: category(test0, i) for i in tv}
    neg0 = {i for i in tv if cat0[i] == 'neg'}
    ok0 = {i for i in tv if cat0[i] != 'neg'}         # inputs that do not fail for the original model
    coll0 = {i for i in tv if test0[i]['plan_obj_box_col_3s'] > 0}
    plans0 = plans(test0, tv)

    summary = {'original': {'repair_parts': repair_parts(rep0, loss0), 'rl2': rep0['l2_3'], 'rcol': rep0['rcol'], **{k: o[k] for k in ('l2_1', 'l2_2', 'l2_3', 'col_1', 'col_2', 'col_3')},
                            'tcol': len(coll0), 'n_negative': len(neg0), 'n_nonnegative': len(ok0)}, 'techniques': {}}
    for key, label, pattern in [t for _, block in model['blocks'] for t in block] + [model['control']]:
        if only and key not in only:
            continue
        runs = [Path(p) for p in sorted(glob.glob(str(results / pattern)))
                if glob.glob(str(Path(p) / 'repair/repair_output/*.patch.pt'))]
        if len(runs) < min_runs:
            print(f'{key}: {len(runs)} finished runs (< {min_runs}), shown as --', flush=True)
            runs = []
        rows = []
        for run in runs:
            dec = decoder(glob.glob(str(run / 'repair/repair_output/*.patch.pt'))[0], dev, load)
            r = scores(planner(dec, repair, repair_pack, dev), rv)
            t_rec = planner(dec, test, test_pack, dev)
            t = scores(t_rec, tv)
            cat = {i: category(t_rec, i) for i in tv}
            v = training_loss(dec, loss_cache)
            rows.append({'run': run.name, 'dfit': 100 * (r['fit'] / rep0['fit'] - 1),
                         'dloss': 100 * (v[fit_loss] / loss0[fit_loss] - 1), 'rl2': r['l2_3'], 'rcol': r['rcol'],
                         'repair_parts': repair_parts(r, v),
                         **{k: t[k] for k in ('l2_1', 'l2_2', 'l2_3', 'col_1', 'col_2', 'col_3')},
                         'tcol': t['rcol'],
                         'repaired': sum(1 for i in neg0 if cat[i] != 'neg'),
                         'broken': sum(1 for i in ok0 if cat[i] == 'neg'),
                         'dev': float(np.linalg.norm(plans(t_rec, tv) - plans0, axis=-1).mean())})
            if any(all(rows[-1][k] == r0[k] for k in KEYS) for r0 in rows[:-1]):
                print(f'{key}: {run.name} is the same model as an earlier run (a deterministic technique), left out')
                rows.pop()
                continue
            print(f'{key:12s} {run.name}: ' + ', '.join(f'{k} {rows[-1][k]:.4g}' for k in KEYS), flush=True)
        summary['techniques'][key] = rows
    return summary


def plans(records, idx):
    """(len(idx), 6, 2) planned waypoints of the frames idx: VAD plans one trajectory per driving command (the
    frame's command is taken), UniAD one. Their distance to the original model's plans, averaged over the
    waypoints and the test frames, is the output deviation 'dev' of a repaired model (m)."""
    out = []
    for i in idx:
        p = records[i]['predictions']
        out.append(p[min(max(records[i].get('ego_fut_cmd_idx', 0), 0), 5)] if len(p) > 1 else p[0])
    return np.asarray(out, dtype=np.float64)


def repair_parts(r, v):
    """The parts of both objectives on the repair split: of fit_ERC the L2 sum and the collision term, of the
    training loss its terms with their weights (L_VAD: imitation, collision, lane boundary, lane direction;
    L_UniAD: imitation, collision)."""
    return {'l2_sum': r['fit'] - COLLISION_WEIGHT * r['rcol'], 'col_term': COLLISION_WEIGHT * r['rcol'],
            **{k: v[k] for k in v if k.startswith(('vad_', 'uniad_'))}}


def add_repair_l2(summary, model):
    """Mean L2 error at 3 s on the repair split ('rl2') for summaries written before it was stored: the L2 sum
    of fit_ERC over the valid repair frames."""
    if 'rl2' in summary['original']:
        return summary
    n = len(valid(json.load(open(model['repair']))))
    for r in [summary['original']] + [r for rows in summary['techniques'].values() for r in rows]:
        r['rl2'] = r['repair_parts']['l2_sum'] / n
    return summary


def sd_cell(mean, sd, fmt):
    """A table cell 'mean +- sd', the standard deviation in a smaller font (\\sd in main.tex)."""
    return f'${mean:{fmt}}$\\sd{{{sd:{fmt}}}}'


def width(text):
    """Rough printed width of a table value (digits 1, minus 1.6, point and comma 0.5), to find a column's widest."""
    return sum(1.6 if ch == '-' else 0.5 if ch in '.,' else 1.0 if ch.isdigit() else 0 for ch in text)


def aligned(column):
    """The cells of one column with their means right-aligned and their +- signs in a line: each mean in a box as
    wide as the widest mean of the column, each standard deviation in a box as wide as the widest one."""
    parts = [re.fullmatch(r'(\\tb\w+\{\d+\} )?(.*?)(\\sd\{[^}]*\})?', c).groups() if c != '--' else None
             for c in column]
    values = [p for p in parts if p]
    if not values:
        return column
    mean = max((v for _, v, _ in values), key=width)
    sd = max((d or '' for _, _, d in values), key=width)
    return [c if p is None else f"{p[0] or ''}\\hphantom{{{mean}}}\\llap{{{p[1]}}}"
            + (f"\\rlap{{{p[2] or ''}}}\\hphantom{{{sd}}}" if sd else '') for c, p in zip(column, parts)]


def report(summary, summary_file, model):
    """Tests, openloop_summary.json and the LaTeX rows."""
    blocks = model['blocks']
    add_repair_l2(summary, model)
    # tests on the test frames: the pairs of TEST_PAIRS under each objective, and each technique with itself
    # across the objectives
    tests = {}
    pairs = [(a + s, b + s) for s in ('', model['loss_key']) for a, b in TEST_PAIRS]
    pairs += [(k + model['loss_key'], k) for k, _, _ in blocks[0][1]]
    pairs += [(a + model['loss_key'], b + model['loss_key']) for a, b in FULLFT_PAIRS] + RANDPERT_PAIRS
    for a, b in pairs:
        ra, rb = summary['techniques'].get(a, []), summary['techniques'].get(b, [])
        if len(ra) < 2 or len(rb) < 2:
            continue
        for k in TEST_KEYS:
            x, y = [r[k] for r in ra], [r[k] for r in rb]
            tests[f'{a} vs {b}: {k}'] = compare(x, y)
    summary['tests'] = tests
    # change of the parts of both objectives on the repair split, mean over the runs (%), e.g. Section sec:why
    p0 = summary['original']['repair_parts']
    summary['repair_parts_change'] = {}
    for key, rows in summary['techniques'].items():
        if rows:
            ch = {k: 100 * (st.mean(r['repair_parts'][k] for r in rows) / p0[k] - 1) for k in p0}
            summary['repair_parts_change'][key] = ch
            print(f'{key:12s} parts on D_rep: ' + '  '.join(f'{k} {v:+.1f}%' for k, v in ch.items()))
    summary_file.write_text(json.dumps(summary, indent=1))
    for name, t in tests.items():
        print(f"{name:45s} p = {t['p']:.4f}, A12 = {t['A12']:.2f}" + (f" ({t['strength']})" if t['strength'] else ''))

    # LaTeX rows of tab:openloop, with the closed-loop cells of closedloop_table.py
    cl_file = CLOSED_LOOP / f"closedloop_batch1_summary{model['suffix']}.json"
    cl = json.loads(cl_file.read_text()).get('cells', {}) if cl_file.exists() else {}
    closed = lambda key: list(cl.get(key, ['--'] * CLOSED_LOOP_COLUMNS))  # noqa: E731
    def cell(rows, k, digits):
        vals = [r[k] for r in rows]
        m = st.mean(vals)
        if len(vals) == 1 or len(set(vals)) == 1:
            return f'${m:.{digits}f}$'
        return sd_cell(m, st.stdev(vals), f'.{digits}f')
    digits = {'dfit': 1, 'dloss': 1, 'rl2': 3, 'rcol': 0, 'l2_1': 3, 'l2_2': 3, 'l2_3': 3, 'col_1': 3, 'col_2': 3, 'col_3': 3,
              'tcol': 1, 'repaired': 0, 'broken': 0}
    orig = {'rl2': f"{summary['original']['rl2']:.3f}", 'rcol': f"{summary['original']['rcol']}",
            'l2_3': f"{summary['original']['l2_3']:.3f}", 'tcol': f"{summary['original']['tcol']}"}
    lines = [('Original', [orig.get(k, '--') for k in SHOWN] + closed('Original')), '\\midrule']
    # reference of each column: the original model (the changes: 0); lower is better; Repaired and Broken have none
    refs = lambda s: {'dfit': 0.0, 'dloss': 0.0, **{k: s['original'][k] for k in ('rl2', 'rcol', 'l2_3', 'tcol')}}  # noqa: E731
    ref = refs(summary)
    shown = lambda key, k, s=summary: round(st.mean([r[k] for r in s['techniques'][key]]), digits[k])  # noqa: E731
    # one colour scale per column for both models (rel_change): the largest relative change over all their approaches
    rows_of = table_blocks(model)
    both = [(summary, rows_of)] + [(add_repair_l2(json.loads(f.read_text()), m), table_blocks(m)) for m in MODELS.values() if m is not model
                                  for f in [summary_file.parent / f"openloop_summary{m['suffix']}.json"] if f.exists()]
    scale = {k: max([rel_change(shown(key, k, s), round(refs(s)[k], digits[k])) for s, bl in both for _, block in bl
                     for key, _, _ in block if s['techniques'].get(key)] or [0]) for k in ref}
    # Repaired (green) and Broken (red): the darker, the larger the share of the negative (non-negative) inputs
    denom = lambda s: {'repaired': s['original'].get('n_negative'), 'broken': s['original'].get('n_nonnegative')}  # noqa: E731
    share = lambda key, k, s=summary: 100.0 * shown(key, k, s) / denom(s)[k]  # noqa: E731
    scale.update({k: max([rel_change(share(key, k, s), 0.0) for s, bl in both if denom(s)[k] for _, block in bl
                          for key, _, _ in block if s['techniques'].get(key)] or [0]) for k in ('repaired', 'broken')})

    for heading, block in rows_of:
        lines.append(f'\\multicolumn{{{1 + len(SHOWN) + CLOSED_LOOP_COLUMNS}}}{{@{{}}l}}{{\\textit{{{heading}}}}} \\\\')
        for key, label, _ in block:
            if key.startswith('LoRA-R'):              # a light rule between repair of selected weights and fine-tuning
                lines.append('\\tbFamilyRule')
            rows = summary['techniques'].get(key, [])
            cells = []
            for k in SHOWN:
                c = cell(rows, k, digits[k]) if rows else '--'
                if rows and k in ref:      # green: better than the original model, red: worse; darker: farther
                    c = shade(shown(key, k), round(ref[k], digits[k]), scale[k], False) + c
                elif rows and k in ('repaired', 'broken') and denom(summary)[k]:
                    c = shade(share(key, k), 0.0, scale[k], k == 'repaired') + c
                cells.append(c)
            lines.append((label, cells + closed(key)))
        if heading != rows_of[-1][0]:
            lines.append('\\midrule')
    rows = [x for x in lines if isinstance(x, tuple)]       # (label, cells): align the cells column by column
    columns = [aligned(list(col)) for col in zip(*(cells for _, cells in rows))]
    done = iter(zip(*columns))
    lines = [x if isinstance(x, str) else f'{x[0]} & ' + ' & '.join(next(done)) + ' \\\\' for x in lines]
    table = TABLES / f"openloop_rows{model['suffix'] or '_vad'}.tex"
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text('% generated by trel/analysis/openloop_table.py; do not edit by hand\n' + '\n'.join(lines) + '\n')
    print(f'table rows: {table}')
    tests_table(tests, model)


# rows of tab:tests: the compared approaches (left vs right), under each objective, and each approach with
# itself across the objectives; the metrics on the test frames, with the direction in which they are better
# approach pairs of the tests, by research question; in each pair the approach on the left has the property that
# the question asks about (gradient descent, localised weights, whole layers)
TEST_GROUPS = [('RQ1: gradient descent vs DE on localised weights', [('LGR', 'E2ERep')]),
               ('RQ2.a: localised vs random weights', [('E2ERep', 'RandomRep'), ('LGR', 'RGR')]),
               ('RQ2.b: whole layers vs localised weights', [('LoRA-R', 'LGR'), ('DenseGR', 'LGR')])]
# Retain supplementary tests in the saved summary, outside the paper's RQ comparisons.
TEST_PAIRS = [p for _, group in TEST_GROUPS for p in group] + [
    ('RGR', 'RandomRep'), ('LoRA-R', 'E2ERep'), ('DenseGR', 'E2ERep')]
# pairs under one objective only: FullFT is used only with the training loss (no results so far, --), and RandPert
# has no objective and changes the weights that E2ERep localised as much as E2ERep with fit_ERC, so it stands in the
# columns of fit_ERC
FULLFT_PAIRS = [('FullFT', 'DenseGR')]
RANDPERT_PAIRS = [('E2ERep', 'RandPert')]


def tests_table(tests, model):
    """LaTeX rows of tab:tests from the tests of report(), with, per objective, the test of the driving score in
    closed loop (Mann-Whitney U and A12 over the runs; closedloop_table.py, key '<a> vs <b>: DS'); -- while there
    are too few finished closed-loop runs for a significant result (stats.testable)."""
    blocks = model['blocks']
    label = {'FullFT': 'FullFT', 'RandPert': 'RandPert', **{key: lab for key, lab, _ in blocks[0][1]}}
    cl_file = CLOSED_LOOP / f"closedloop_batch1_summary{model['suffix']}.json"
    tests = {**tests, **(json.loads(cl_file.read_text()).get('tests', {}) if cl_file.exists() else {})}
    keys = [(k, k in HIGHER_IS_BETTER) for k in TEST_KEYS] + [('DS', True)]       # DS: higher is better
    width = 2 * len(keys) + 1
    heading = lambda text: f'\\multicolumn{{{width}}}{{@{{}}l}}{{\\textit{{{text}}}}} \\\\'  # noqa: E731
    lines = []
    for i, (title, group) in enumerate(TEST_GROUPS):
        if i and title[:3] != TEST_GROUPS[i - 1][0][:3]:
            lines.append('\\midrule')                # a rule between research questions, a gap within one
        elif i:
            lines.append('\\addlinespace[3pt]')
        lines.append(heading(title))
        lines += [f'{label[a]} vs {label[b]} & ' + ' & '.join(
            test_mark(tests.get(f'{a}{s} vs {b}{s}: {k}'), up) for s in ('', model['loss_key']) for k, up in keys)
            + ' \\\\' for a, b in group]
    lk, empty = model['loss_key'], ' &' * len(keys)
    lines += ['\\addlinespace[3pt]', heading('RQ2.c: beyond the planning head')]
    lines += [f'{label[a]} vs {label[b]}{empty} & ' + ' & '.join(test_mark(tests.get(f'{a}{lk} vs {b}{lk}: {k}'), up)
                                                                for k, up in keys) + ' \\\\' for a, b in FULLFT_PAIRS]
    # RQ3: each approach with the training loss against itself with fit_ERC (in the columns of fit_ERC)
    lines += ['\\midrule', heading(f"RQ3: {model['loss']} vs \\fitnessConTwo, each approach")]
    lines += [f'{lab} & ' + ' & '.join(test_mark(tests.get(f"{key}{lk} vs {key}: {k}"), up)
                                       for k, up in keys)
              + empty + ' \\\\' for key, lab, _ in blocks[0][1]]
    lines += ['\\midrule', heading('RQ4: optimised vs random change')]
    lines += [f'{label[a]} vs {label[b]} & ' + ' & '.join(test_mark(tests.get(f'{a} vs {b}: {k}'), up) for k, up in keys)
              + empty + ' \\\\' for a, b in RANDPERT_PAIRS]
    # closed loop: the driving score of each approach against the original model (no open-loop test: the original model
    # is deterministic, so its runs would all be the same; its closed-loop runs differ, CARLA is not deterministic)
    lines += ['\\midrule', heading('Closed loop: against \\origModel, driving score')]
    lines += [f'{lab} vs \\origModel & ' + ' & '.join(
        test_mark(tests.get(f'{key}{s} vs Original: DS'), True) if k == 'DS' else '' for s in ('', model['loss_key'])
        for k, _ in keys) + ' \\\\' for key, lab, _ in blocks[0][1]]
    ds = lambda key: test_mark(tests.get(f'{key} vs Original: DS'), True)  # noqa: E731
    lines += [f"FullFT vs \\origModel{empty}{' &' * len(keys)} {ds('FullFT' + lk)} \\\\",
              f"RandPert vs \\origModel{' &' * len(keys)} {ds('RandPert')}{empty} \\\\"]
    table = TABLES / f"openloop_tests_rows{model['suffix'] or '_vad'}.tex"
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text('% generated by trel/analysis/openloop_table.py; do not edit by hand\n' + '\n'.join(lines) + '\n')
    print(f'test table rows: {table}')


if __name__ == '__main__':
    main()
