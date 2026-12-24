"""Gradient-based repair of the planning MLP (--model VAD: ego_fut_decoder, UniAD: reg_branch): runs of one technique
(techniques.py, trained by training.py), each followed by the open-loop evaluation on the test
frames. The repair, selection and test frames are loaded once and shared by all runs.

With several --lr values (and, for lora, several --rank values; several --batch-size values) the
learning rate (and the rank, the batch size) is chosen first on the selection frames, as E2ERep's configuration
(trel/repair/select_e2erep_config.py): --lr-runs training runs per candidate (run k with
seed + k - 1 and the k-th --localized file; one run for dense if all candidates are full batch,
which is then deterministic), compared on
the selection frames by their #colls first and then their mean L2 error (objectives vad, uniad: by the
model's training loss, the score their steps are chosen by), a difference counting only
if Cohen's d of the runs is not negligible (mytools/stats/calculate_cohensd.py). The test frames
are not used. The trials are written to <out>/<technique>_lr_selection.json, after every candidate; candidates that this
file already holds (same seed, weights and --epochs) are not run again, so a grid can be extended. The reported runs
1..--num-runs then train with the chosen candidate and the same seeds and weights as runs 1.. of
the selection.

Each run k is written to <out>/<technique>_<k>/ as E2ERep's runs are by scripts/run_experiment.py:
repair/repair.log                       the training log;
repair/repair_output/                   the lossless patch against the base checkpoint
                                        (repair_common.ckpt_patch) and metrics.json (repair and
                                        selection metrics before/after, history);
open_loop_eval/<model>_base_rep_val.{json,log}  the test frames scored as test.py scores them
                                        (repair_common.frame_cache.evaluate_vad_planner /
                                        evaluate_uniad_planner; for VAD the evaluation of E2ERep's runs).
UniAD uses the vadRule JSONs of its baselines (baseline/convert_uniad_to_vad_metrics.py), as E2ERep does.
With several --localized files (lgr, rgr), run k uses the k-th: e.g. the weights localised by
E2ERep's run k, so that the two optimisers are compared on the same weights.

  python trel/repair/run_gradient_repair.py --technique lgr --num-runs 5 \\
      --localized trel/results/openloop/e2erep_vad_base/*/repair/repair_output/localized_weights.json \\
      --out trel/results/openloop/lgr_vad_base

--technique randpert is the control without an objective (techniques.randpert): run k perturbs the weights localised
by the k-th --source run of E2ERep at random, as far per layer as that run changed them, and is written and evaluated
as above (no training, no repair frames, no selection):
  python trel/repair/run_gradient_repair.py --technique randpert --num-runs 5 --device cpu \\
      --source trel/results/openloop/e2erep_vad_base/VAD_base_* --out trel/results/openloop/randpert_vad_base
"""
import argparse
import hashlib
import itertools
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'Bench2DriveZoo'), str(REPO / 'mytools' / 'stats')]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from calculate_cohensd import cohens_d, effect_magnitude  # noqa: E402

from repair_common.ckpt_patch import save_repaired  # noqa: E402
from repair_common.frame_cache import (evaluate_uniad_planner, evaluate_vad_planner, occ_pack_path,  # noqa: E402
                                       save_planner_eval)
from trel.repair.cache import load_frames  # noqa: E402
from trel.repair.techniques import MODELS, TECHNIQUES, randpert  # noqa: E402
from trel.repair.training import Hyper, metrics, train  # noqa: E402

TAG = {'lgr': 'LGR', 'rgr': 'RGR', 'lora': 'LoRA-R', 'dense': 'DenseGR', 'randpert': 'RandPert'}
# Per model: the original model's baselines (repair, selection, test), its checkpoint and its evaluation
B = REPO / 'baseline'
DEFAULTS = {
    'VAD': {'repair_json': B / 'VAD/b2d_full/vad_base_baseline_b2d_infos_full_repair_132clips.json',
            'select_json': B / 'VAD/b2d_full/vad_base_baseline_b2d_infos_full_selection_44clips.json',
            'test_json': B / 'VAD/b2d_val/vad_base_baseline_b2d_infos_val.json',
            'checkpoint': REPO / 'Bench2DriveZoo/ckpts/vad_b2d_base.pth', 'evaluate': evaluate_vad_planner},
    'UniAD': {'repair_json': B / 'UniAD/b2d_full/uniad_base_baseline_b2d_infos_full_repair_132clips_vadRule.json',
              'select_json': B / 'UniAD/b2d_full/uniad_base_baseline_b2d_infos_full_selection_44clips_vadRule.json',
              'test_json': B / 'UniAD/b2d_val/uniad_base_baseline_b2d_infos_val_vadRule.json',
              'checkpoint': REPO / 'Bench2DriveZoo/ckpts/uniad_base_b2d.pth', 'evaluate': evaluate_uniad_planner},
}


def run_one(args, hyper, k, fit, sel, test, localized, out):
    """Run k: train, save the best decoder as a patch, evaluate it on the test frames."""
    (out / 'repair' / 'repair_output').mkdir(parents=True, exist_ok=True)
    (out / 'open_loop_eval').mkdir(exist_ok=True)
    with open(out / 'repair' / 'repair.log', 'w') as logf:
        def log(msg):
            print(msg, flush=True)
            logf.write(msg + '\n')
            logf.flush()

        seed = args.seed + k - 1
        log(f'technique {args.technique}, run {k}, seed {seed}, {hyper}' + (f', weights {localized}' if localized else ''))
        ckpt = torch.load(args.checkpoint, map_location='cpu')
        final, record = train(ckpt['state_dict'], args.technique, fit, sel, hyper, localized=localized, seed=seed, log=log)

        # best decoder -> full checkpoint -> lossless patch against the base checkpoint
        prefix = MODELS[args.model]['prefix']
        for n, v in final.state_dict().items():
            ckpt['state_dict'][prefix + n] = v.cpu().to(ckpt['state_dict'][prefix + n].dtype)
        out_dir = out / 'repair' / 'repair_output'
        patch = save_repaired(args.checkpoint, ckpt, out_dir, f'{args.model}_repaired')
        json.dump(dict(args=vars(args), run=k, seed=seed, localized=localized, hyper=vars(hyper),
                       patch=Path(patch).name, **record), open(out_dir / 'metrics.json', 'w'), indent=1)
        if args.technique == 'rgr':                    # the random weights, as E2ERep writes its localised ones
            json.dump({'rep_method': f'random (rgr, seed {seed})', 'repair_json': str(args.repair_json),
                       'weights': [{'layer': f'{prefix}{li}', 'i': int(i), 'j': int(j)}
                                   for li, i, j in record['trained_entries']]},
                      open(out_dir / 'localized_weights.json', 'w'), indent=1)

        means = save_planner_eval(
            DEFAULTS[args.model]['evaluate'](final, test, occ_pack_path(args.test_json), fit.feats.device),
            out / 'open_loop_eval' / f'{args.model.lower()}_base_rep_val.json',
            f'cached evaluation (planning head on the cached decoder inputs)\nrun: {out}\n'
            f'frames: {args.test_json}\noccupancy: {occ_pack_path(args.test_json)}')
        log(f'  test: L2 3s {means["plan_L2_3s"]:.4f}, box collision 3s {means["plan_obj_box_col_3s"]:.5f}')


def run_randpert(args, k, source, sel, test, out):
    """Run k of RandPert: perturb the weights localised by the E2ERep run `source`, save the model as a patch,
    evaluate it on the test frames (as run_one)."""
    from repair_common.ckpt_patch import load_patched
    (out / 'repair' / 'repair_output').mkdir(parents=True, exist_ok=True)
    (out / 'open_loop_eval').mkdir(exist_ok=True)
    with open(out / 'repair' / 'repair.log', 'w') as logf:
        def log(msg):
            print(msg, flush=True)
            logf.write(msg + '\n')
            logf.flush()

        seed = args.seed + k - 1
        src_dir = source / 'repair' / 'repair_output'
        localized = json.load(open(src_dir / 'localized_weights.json'))
        patches = sorted(src_dir.glob('*.patch.pt'))
        if not localized['rep_method'].startswith('Arachne') or len(patches) != 1:
            raise SystemExit(f'{source} is not a run of E2ERep with one repaired model')
        patch_in = patches[0]
        log(f'technique randpert, run {k}, seed {seed}, from {source}')
        ckpt = torch.load(args.checkpoint, map_location='cpu')
        repaired = load_patched(str(patch_in), base_path=args.checkpoint)
        repaired = repaired.get('state_dict', repaired)
        entries = [(int(w['layer'].rsplit('.', 1)[1]), w['i'], w['j']) for w in localized['weights']]
        final, record = randpert(ckpt['state_dict'], repaired, entries, sel, args.model, seed, log=log)

        prefix = MODELS[args.model]['prefix']
        for n, v in final.state_dict().items():
            ckpt['state_dict'][prefix + n] = v.cpu().to(ckpt['state_dict'][prefix + n].dtype)
        out_dir = out / 'repair' / 'repair_output'
        patch = save_repaired(args.checkpoint, ckpt, out_dir, f'{args.model}_repaired')
        before = metrics(MODELS[args.model]['load'](torch.load(args.checkpoint, map_location='cpu')['state_dict'],
                                                    sel.feats.device), sel)
        json.dump(dict(args=vars(args), run=k, seed=seed, source=str(source), source_patch=str(patch_in),
                       patch=Path(patch).name, **record, before={'select': before}, after={'select': metrics(final, sel)}),
                  open(out_dir / 'metrics.json', 'w'), indent=1)
        means = save_planner_eval(
            DEFAULTS[args.model]['evaluate'](final, test, occ_pack_path(args.test_json), sel.feats.device),
            out / 'open_loop_eval' / f'{args.model.lower()}_base_rep_val.json',
            f'cached evaluation (planning head on the cached decoder inputs)\nrun: {out}\n'
            f'frames: {args.test_json}\noccupancy: {occ_pack_path(args.test_json)}')
        log(f'  test: L2 3s {means["plan_L2_3s"]:.4f}, box collision 3s {means["plan_obj_box_col_3s"]:.5f}')


def select_lr(args, hyper, fit, sel, localized, record_file):
    """The (rank, learning rate, batch size) of args.rank x args.lr x args.batch_size chosen on the
    selection frames: #colls first, then the mean L2 error, over --lr-runs runs per candidate (module docstring)."""
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    own = f'fit_{hyper.objective}' if hyper.objective in ('vad', 'uniad') else None   # the model's training loss
    setting = {'technique': args.technique, 'localized': localized[:args.lr_runs], 'seed': args.seed, 'epochs': args.epochs}
    if any(localized):                                 # the same path may hold newly localised weights
        setting['weights_md5'] = [hashlib.md5(Path(w).read_bytes()).hexdigest() for w in localized[:args.lr_runs]]
    setting.update(objective=args.objective, model=args.model)
    earlier = json.load(open(record_file)) if record_file.exists() else {}
    if earlier and any(earlier.get(k) != v for k, v in setting.items()):
        raise SystemExit(f'{record_file} holds trials of another setting')
    done = {(t['rank'], t['lr'], t['batch_size']): t for t in earlier.get('trials', [])}
    record_file.parent.mkdir(parents=True, exist_ok=True)
    trials = []
    for rank, lr, bs in itertools.product(args.rank or [None], args.lr, args.batch_size):
        runs = 1 if args.technique == 'dense' and not bs else args.lr_runs   # full-batch DenseGR is deterministic
        if len(done.get((rank, lr, bs or None), {}).get('runs', [])) == runs:
            trials.append(done[rank, lr, bs or None])
            print(f'== {"" if rank is None else f"rank {rank}, "}learning rate {lr:g}, batch {bs or "full"}: from {record_file}', flush=True)
            continue
        res = []
        for k in range(1, runs + 1):
            print(f'== {"" if rank is None else f"rank {rank}, "}learning rate {lr:g}, '
                  f'batch {bs or "full"}, run {k}/{runs} on the selection frames', flush=True)
            _, record = train(ckpt['state_dict'], args.technique, fit, sel,
                              replace(hyper, lr=lr, rank=rank, batch_size=bs or None),
                              localized=localized[k - 1], seed=args.seed + k - 1)
            res.append({'run': k, 'select': record['after']['select'], 'best_step': record['best_step'],
                        'seconds': record['seconds']})
        trials.append({'rank': rank, 'lr': lr, 'batch_size': bs or None, 'runs': res,
                       'colls': [r['select']['collisions'] for r in res],
                       'mean_l2': [r['select']['mean_l2'] for r in res],
                       **({own: [r['select'][own] for r in res]} if own else {})})
        done[rank, lr, bs or None] = trials[-1]
        json.dump({**setting, 'trials': list(done.values())}, open(record_file, 'w'), indent=1)   # not chosen yet

    def beats(a, b, m):
        """a lower than b on metric m by a non-negligible effect (any difference if both have one run,
        or no spread, as runs that all keep the original model)."""
        x, y = np.asarray(a[m], float), np.asarray(b[m], float)
        if x.mean() >= y.mean():
            return False
        d = None if len(x) + len(y) < 3 else cohens_d(x, y)
        return d is None or effect_magnitude(d) != 'negligible'

    if own:   # the objective's own score, as the step is chosen
        rule = f"{own} (the model's training loss); Cohen d not negligible"
        kept = [t for t in trials if not any(beats(o, t, own) for o in trials if o is not t)]
        best = min(kept, key=lambda t: np.mean(t[own]))
    else:
        rule = '#colls first, then mean L2; Cohen d not negligible'
        first = [t for t in trials if not any(beats(o, t, 'colls') for o in trials if o is not t)]
        kept = [t for t in first if not any(beats(o, t, 'mean_l2') for o in first if o is not t)]
        best = min(kept, key=lambda t: (np.mean(t['colls']), np.mean(t['mean_l2'])))
    json.dump({**setting, 'runs_per_lr': [len(t['runs']) for t in trials],
               'rule': rule, 'chosen_rank': best['rank'],
               'chosen_lr': best['lr'], 'chosen_batch_size': best['batch_size'],
               'trials': trials}, open(record_file, 'w'), indent=1)
    label = lambda t: ('' if t['rank'] is None else f"r={t['rank']}, ") + f"lr={t['lr']:g}, bs={t['batch_size'] or 'full'}"  # noqa: E731
    print('candidates (selection, mean over runs): '
          + '; '.join(f"{label(t)}: #colls {np.mean(t['colls']):.1f}, L2 {np.mean(t['mean_l2']):.4f}" for t in trials)
          + f" -> {label(best)}", flush=True)
    return best['rank'], best['lr'], best['batch_size']


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', choices=tuple(DEFAULTS), default='VAD')
    ap.add_argument('--technique', choices=TECHNIQUES + ('randpert',), required=True)
    ap.add_argument('--source', nargs='+', help='randpert: the E2ERep run folders whose localised weights to perturb, run k the k-th')
    ap.add_argument('--num-runs', type=int, default=1)
    ap.add_argument('--localized', nargs='+', help="E2ERep's localized_weights.json (lgr, rgr); "
                    "one per run, or one for all runs")
    ap.add_argument('--rank', type=int, nargs='+', help='LoRA rank (lora), or several to choose from on the selection frames')
    ap.add_argument('--objective', choices=('erc', 'er', 'vad', 'uniad'), default='erc',
                    help="counterpart of E2ERep's fitness: erc (L2 + soft collision) or er (L2 only); or vad / uniad, "
                         "the model's own training loss (needs the plan context packs of the repair and selection JSONs)")
    h = Hyper()
    ap.add_argument('--keep', type=float, default=h.keep, help='lambda_k of the keep term (0 = no keep term)')
    ap.add_argument('--margins', nargs='+', help="collision margins and weights, m:w or side,front:w, e.g. 0:2.5 0.5:1 1:0.25 or 1.15,0:1 "
                    "(default: those of the model's training loss, trel.repair.losses.MARGINS)")
    ap.add_argument('--lambda-col', type=float, default=h.lambda_col, help='lambda_c')
    ap.add_argument('--lr', type=float, nargs='+', default=[h.lr],
                    help='learning rate, or a grid of them to choose from on the selection frames')
    ap.add_argument('--lr-runs', type=int, default=10,
                    help='runs per learning rate when choosing it (as the 10 runs per configuration of E2ERep)')
    ap.add_argument('--batch-size', type=int, nargs='+', default=[0],
                    help='repair frames per step, in a seeded random order (0 = all, full batch), '
                         'or several to choose from on the selection frames')
    ap.add_argument('--epochs', type=int, help='train as the released models (AdamW, warm-up, cosine decay; '
                    'trel/repair/training.py) for this many epochs, instead of --steps, --eval-every and --patience')
    ap.add_argument('--steps', type=int, default=h.steps)
    ap.add_argument('--eval-every', type=int, default=h.eval_every)
    ap.add_argument('--patience', type=int, default=h.patience)
    ap.add_argument('--seed', type=int, default=0, help='seed of run 1; run k uses seed + k - 1')
    for k in ('repair_json', 'select_json', 'test_json', 'checkpoint'):
        ap.add_argument('--' + k.replace('_', '-'), help=f"default: the model's ({DEFAULTS['VAD'][k].relative_to(REPO)} for VAD)")
    ap.add_argument('--device', default='cuda', help='cpu leaves the GPU to closed-loop runs (the planning MLP is small)')
    ap.add_argument('--out', required=True, help='base folder of the runs')
    args = ap.parse_args()
    for k in ('repair_json', 'select_json', 'test_json', 'checkpoint'):
        setattr(args, k, getattr(args, k) or str(DEFAULTS[args.model][k]))
    natural = lambda f: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', str(f))]  # noqa: E731
    if args.technique == 'randpert':
        if not args.source or len(args.source) < args.num_runs:
            ap.error(f'randpert needs --source with at least --num-runs ({args.num_runs}) E2ERep run folders')
        dev = torch.device(args.device)
        sel = load_frames(args.select_json, dev, args.model, dist=False)
        test = json.load(open(args.test_json))
        for k, source in enumerate(sorted(args.source, key=natural)[:args.num_runs], 1):
            out = Path(args.out) / f'RandPert_{k}'
            if (out / 'repair' / 'repair_output' / 'metrics.json').exists():
                raise SystemExit(f'{out} already holds a run; remove it or choose another --out')
            print(f'== run {k}/{args.num_runs}: {out}', flush=True)
            run_randpert(args, k, Path(source), sel, test, out)
        return
    if args.objective in ('vad', 'uniad') and args.objective != args.model.lower():
        ap.error(f'--objective {args.objective} is the training loss of the other model')
    grid = len(args.lr) > 1 or len(args.rank or []) > 1 or len(args.batch_size) > 1
    need = max(args.num_runs, args.lr_runs if grid else 0)
    if args.technique in ('lgr', 'rgr'):
        if not args.localized or (len(args.localized) != 1 and len(args.localized) < need):
            ap.error(f'--localized needs one file, or one per run ({need})')
        # natural order: E2ERep's run 10 after run 9, not after run 1
        localized = sorted(args.localized, key=natural) if len(args.localized) > 1 else args.localized * need
    else:
        localized = [None] * need
    if args.technique == 'lora' and not args.rank:
        ap.error('--rank is required for lora')
    if args.technique != 'lora' and args.rank:
        ap.error('--rank is for lora only')
    if args.epochs and 0 in args.batch_size:
        ap.error('--epochs needs a batch size')

    dev = torch.device(args.device)
    t0 = time.time()
    dist = args.objective == 'erc'                     # the soft collision of L_ERC
    fit = load_frames(args.repair_json, dev, args.model, dist)
    sel = load_frames(args.select_json, dev, args.model, dist)
    test = json.load(open(args.test_json))
    print(f'frames: repair {fit.n}, selection {sel.n}, test {len(test)} ({time.time() - t0:.0f} s)', flush=True)

    hyper = Hyper(lr=args.lr[0], steps=args.steps, eval_every=args.eval_every, patience=args.patience,
                  keep=args.keep, lambda_col=args.lambda_col,
                  margins=tuple((*map(float, m.split(':')[0].split(',') * (2 - m.count(','))), float(m.split(':')[1]))
                                for m in args.margins) if args.margins else None,
                  rank=(args.rank or [None])[0],
                  objective=args.objective, batch_size=args.batch_size[0] or None, epochs=args.epochs)
    tag = TAG[args.technique] + (f'{args.rank[0]}' if args.technique == 'lora' and len(args.rank) == 1 else '') \
        + (f'_keep{args.keep:g}' if args.keep > 0 else '') + (f'_{args.objective}' if args.objective in ('vad', 'uniad') else '') \
        + (f'_bs{args.batch_size[0]}' if len(args.batch_size) == 1 and args.batch_size[0] else '')
    if grid:
        hyper.rank, hyper.lr, hyper.batch_size = select_lr(args, hyper, fit, sel, localized, Path(args.out) / f'{tag}_lr_selection.json')
    for k in range(1, args.num_runs + 1):
        out = Path(args.out) / f'{tag}_{k}'
        if (out / 'repair' / 'repair_output' / 'metrics.json').exists():
            raise SystemExit(f'{out} already holds a run; remove it or choose another --out')
        print(f'== run {k}/{args.num_runs}: {out}', flush=True)
        run_one(args, hyper, k, fit, sel, test, localized[k - 1], out)


if __name__ == '__main__':
    main()
