"""Closed-loop results of the repaired VAD (--model UniAD: UniAD) models on batch 1 of Bench2Drive220 (44 routes,
one per scenario type; leaderboard/data/bench2drive220_batches.json): the closed-loop columns of the model's
results table in the paper (tab:openloop, tab:openloopuniad; openloop_table.py writes the rows and takes these
columns from the summary below).

A run is one closed-loop drive of one model over the 44 routes. Run k of an approach drives the model of its
open-loop run k (trel/closed_loop/run_batch.sh). Runs of the full 220 routes (seed<k>_bench2drive220_*) count
with their 44 batch-1 routes when the model has no batch-1 run. Only runs with all 44 routes are reported.
Per run, as Bench2Drive scores (tools/merge_route_json.py, tools/efficiency_smoothness_benchmark.py): driving
score DS (mean over the routes), route completion RC, infraction penalty IP (means of score_route and
score_penalty), success rate SR (routes with status Completed or Perfect and no infraction other than
min_speed_infractions), efficiency Eff (speed relative to the surrounding traffic, mean of the min_speed
infractions of a route, over the routes that have one) and comfortness Comf (share of the 2 s segments of a route
whose accelerations, jerks and yaw rates stay within the human bounds, from metric_info.json; mean over the
routes, %). The table gives DS, SR, Eff and Comf, the metrics of the conference version (RC and IP only in the
text), as mean +- standard deviation over the runs of an approach. One block of rows per
objective, as in the open-loop table; green (red): better (worse) than the original model, darker the farther (one scale per column for both models, by the change relative to the original model; stats.rel_change).
Every approach, DenseGR too (mini-batches in a random order), gives five different models for each driving model;
all five are driven.
Tests (trel/analysis/stats.py, as in ContrRep, GECCO 2024):
  per route   each approach against the original model: Wilcoxon signed-rank test of the per-route DS, the mean
              over the approach's runs against the mean over the original model's runs; also Holm-corrected
              ('p_holm') over all approaches with a finished run;
  per run     the approach pairs of the open-loop tests (openloop_table.TEST_PAIRS) under each objective, each
              approach with itself across the objectives, and each approach against the original model: Mann-Whitney U
              and A12 of the runs' DS; only with enough runs for a significant result (stats.testable);
              the control RandPert (no objective; openloop_table.py) against E2ERep and the original model, per run,
              and per route outside the Holm family of the repair approaches;
  abilities   per Bench2Drive ability (the scenario types of tools/ability_benchmark.py; a route may count for two),
              the DS and the SR over the ability's routes, mean over the runs, and the share of drives that stop or
              get blocked, collide with a vehicle, or leave their lane. Unlike that script, which checks in CARLA
              whether the car passed the scenario, the whole route counts. Descriptive only, no tests.
  behaviour   per run, from the agent's log (meta/*.json of each route, every 10 ticks, 0.5 s): mean speed, share
              of time standing still (speed < 0.1 m/s), share of time braking, and mean planned (desired) speed;
              the standstill at the end of an unfinished route is left out; and Comf (above). Runs already in the
              previous summary (same folder) are not read again. Descriptive only, no tests.
  open loop vs closed loop   Spearman correlation, over all repaired models with a finished run (the control
              RandPert is no repair and is left out of this and of all analyses that pool the repaired models), of the open-loop
              test metrics of the model (trel/results/openloop/openloop_summary.json, run k of the approach)
              with its DS, SR, Eff and Comf (the closed-loop metrics of the conference version), and of its driving behaviour (speed, standing still, planned speed, braking) with its DS.
              Each also without the random-weight controls RandomRep and RGR ('..., no controls'): they barely
              change the model, so over all models they alone can produce a correlation.
  transfer    which open-loop gains carry over to the driving (models that improve both open-loop test metrics),
              the routes each approach loses or gains against the original model's stable routes and how it fails
              them, and the routes on which all runs of an approach differ from all runs of the original model
              (transfer()). Descriptive.

  python trel/analysis/closedloop_table.py [--model UniAD]   (in the b2d_zoo environment, for scipy)
  then python trel/analysis/openloop_table.py [--model UniAD] --tests-only, which writes the table rows
Outputs: trel/results/closed_loop/closedloop_batch1_summary.json (UniAD: closedloop_batch1_summary_uniad.json; per
         run and route, and the table cells of every approach)
"""
import ast
import glob
import json
import re
import statistics as st
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trel.analysis.stats import compare, holm, per_route, rel_change, shade, testable  # noqa: E402
from tools.efficiency_smoothness_benchmark import seg_compute_comfort_metric  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CL = REPO / 'trel/results/closed_loop'
BATCHES = REPO / 'leaderboard/data/bench2drive220_batches.json'
ABILITY_SCRIPT = REPO / 'tools/ability_benchmark.py'      # Bench2Drive's ability -> scenario types (needs carla to import)
# the folder of the paper, or trel/results/tables if it does not exist
TABLES = (REPO / 'ISSRE_2026_TRel_FT' if (REPO / 'ISSRE_2026_TRel_FT').is_dir() else REPO / 'trel/results') / 'tables'
RANDOM_CONTROLS = ('RandomRep', 'RGR')                  # approaches on random weights, with either objective
CONTROL = 'RandPert'                                    # no objective: in the tables and its own tests, not a repair
NOT_REPAIRED = ('Original', CONTROL)
STOPPED = ('Failed - Stopped after standing still', 'Failed - Agent got blocked')   # route statuses

# row blocks of the table, one per objective: (heading, [(key, label, approach folder)])
VAD_BLOCKS = [
    ('\\fitnessConTwo / \\lossConTwo', [
        ('E2ERep', '\\ourtool', 'e2erep_vad_base'),
        ('RandomRep', 'RandomRep', 'randomrep_vad_base'),
        ('LGR', 'LGR', 'lgr_vad_base'),
        ('RGR', 'RGR', 'rgr_vad_base'),
        ('LoRA-R', 'LoRA-R', 'lora_vad_base'),
        ('DenseGR', 'DenseGR', 'densegr_vad_base')]),
    ('\\lossVAD', [
        ('E2ERep-V', '\\ourtool', 'e2erep_vadloss_vad_base'),
        ('RandomRep-V', 'RandomRep', 'randomrep_vadloss_vad_base'),
        ('LGR-V', 'LGR', 'lgr_vadloss_vad_base'),
        ('RGR-V', 'RGR', 'rgr_vadloss_vad_base'),
        ('LoRA-R-V', 'LoRA-R', 'lora_vadloss_vad_base'),
        ('DenseGR-V', 'DenseGR', 'densegr_vadloss_vad_base')]),
]
UNIAD_BLOCKS = [
    (heading, [(key, label, folder.replace('vad_base', 'uniad_base')) for key, label, folder in block])
    for heading, block in VAD_BLOCKS[:1]] + [
    ('\\lossUniAD', [
        (key[:-2] + '-U', label, folder.replace('vadloss_vad_base', 'uniadloss_uniad_base'))
        for key, label, folder in VAD_BLOCKS[1][1]])]
# per model: the blocks, the folder of the original model, the key suffix of the training loss (as in
# openloop_table.py), the open-loop summary and the suffix of the closed-loop summary
MODELS = {
    'VAD': {'blocks': VAD_BLOCKS, 'orig': 'orig_vad_base', 'loss_key': '-V', 'control': (CONTROL, CONTROL, 'randpert_vad_base'),
            'openloop': REPO / 'trel/results/openloop/openloop_summary.json', 'suffix': ''},
    'UniAD': {'blocks': UNIAD_BLOCKS, 'orig': 'orig_uniad_base', 'loss_key': '-U',
              'control': (CONTROL, CONTROL, 'randpert_uniad_base'),
              'openloop': REPO / 'trel/results/openloop/openloop_summary_uniad.json', 'suffix': '_uniad'},
}


def success(rec):
    return rec['status'] in ('Completed', 'Perfect') and \
        not any(v for k, v in rec['infractions'].items() if k != 'min_speed_infractions')


def run_routes(run_dir, batch):
    """{route id: record} of the batch routes that the run finished. Routes that the simulator or the agent's setup
    ended say nothing about the model: they count as not driven, so the run stays incomplete until they are rerun."""
    out = {}
    for f in glob.glob(str(run_dir / 'g*' / 'result.json')):
        for rec in json.load(open(f))['_checkpoint']['records']:
            rid = rec['route_id'].split('_')[1]
            if any(s in rec['status'] for s in ('Simulation crashed', 'Agent crashed', "couldn't be set up")):
                print(f"{run_dir.parent.name}/{run_dir.name}: route {rid} not driven ({rec['status']})")
            elif rid in batch:
                out[rid] = rec
    return out


def runs_of(folder, batch):
    """{run name: {route: record}} of the complete runs (all batch routes) of an approach folder;
    a model's batch-1 run is preferred to its run of the 220 routes."""
    runs = {}
    for d in sorted((CL / folder).glob('*_gpu_still30')):
        m = re.match(r'(seed|run)(\d+)_(batch1|bench2drive220)_', d.name)
        if not m:
            continue
        key = f'{m[1]}{m[2]}'
        if key in runs and m[3] == 'bench2drive220':
            continue
        recs = run_routes(d, batch)
        if len(recs) == len(batch):
            runs[key] = {'dir': str(d.relative_to(REPO)), 'routes': recs}
    return runs


def efficiency(rec):
    """Speed relative to the surrounding traffic (%) of a route, as tools/efficiency_smoothness_benchmark.py: the
    mean of its min_speed infractions, those above 1000% left out; None without one."""
    vals = [float(re.search(r'\b\d+\.?\d*%', x).group().rstrip('%')) for x in rec['infractions']['min_speed_infractions']]
    vals = [v for v in vals if v <= 1000]
    return st.mean(vals) if vals else None


def scores(recs):
    r = list(recs.values())
    eff = [e for e in map(efficiency, r) if e is not None]
    return {'ds': st.mean(x['scores']['score_composed'] for x in r),
            'rc': st.mean(x['scores']['score_route'] for x in r),
            'ip': st.mean(x['scores']['score_penalty'] for x in r),
            'sr': 100.0 * sum(success(x) for x in r) / len(r),
            'eff': st.mean(eff) if eff else 0.0}


def other_summaries(model):
    """The closed-loop summaries of the other models (for the colour scale that the models share)."""
    return [json.loads(summary_path(n).read_text()) for n, m in MODELS.items() if m is not model and summary_path(n).exists()]


def summary_path(model):
    return CL / f"closedloop_batch1_summary{MODELS[model]['suffix']}.json"


def cell(vals, fmt):
    if len(vals) == 1:
        return f'${vals[0]:{fmt}}$'
    return f'${st.mean(vals):{fmt}}$\\sd{{{st.stdev(vals):{fmt}}}}'     # sd in a smaller font (\sd in main.tex)


# closed-loop columns of the table, as in the conference version: (score, format); higher is better for all
COLUMNS = [('ds', '.1f'), ('sr', '.1f'), ('eff', '.1f'), ('comf', '.1f')]


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', choices=list(MODELS), default='VAD')
    model = MODELS[ap.parse_args().model]
    batch = set(json.load(open(BATCHES))['batches'][0])
    summary = {'routes': sorted(batch, key=int), 'approaches': {}}
    scored = {}                                        # approach -> the score dicts of its runs, in summary order

    def record(key, runs):
        """scores of the runs of an approach under one objective, stored in the summary"""
        sc = [scores(r['routes']) for r in runs.values()]
        summary['approaches'][key] = {
            name: {'dir': r['dir'], **s,
                   'route_ds': {k: v['scores']['score_composed'] for k, v in r['routes'].items()},
                   'route_success': {k: success(v) for k, v in r['routes'].items()},
                   'route_status': {k: v['status'] for k, v in r['routes'].items()},
                   'route_infractions': {k: sorted(i for i, x in v['infractions'].items() if x)
                                         for k, v in r['routes'].items()},
                   'route_save': {k: v['save_name'] for k, v in r['routes'].items()}}
            for (name, r), s in zip(runs.items(), sc)}
        scored[key] = sc
        print(f'{key:12s} runs {len(sc)}  DS ' + ' '.join(f"{s['ds']:.2f}" for s in sc))
        return sc

    orig_runs = runs_of(model['orig'], batch)
    summary['scenario'] = {k: v['scenario_name'].rsplit('_', 1)[0] for r in orig_runs.values() for k, v in r['routes'].items()}
    orig = record('Original', orig_runs)
    blocks = [(heading, [(label, key, record(key, runs_of(folder, batch))) for key, label, folder in block])
              for heading, block in model['blocks'] + [('No objective (control)', [model['control']])]]
    summary['abilities'] = abilities(summary, model)
    path = summary_path(ap.parse_args().model)
    old = json.loads(path.read_text()).get('behaviour', {}) if path.exists() else {}
    summary['behaviour'] = beh = behaviour(summary, old)
    for key, runs in summary['approaches'].items():     # Comf, read with the behaviour, joins the scores
        for (name, r), s in zip(runs.items(), scored[key]):
            r['comf'] = s['comf'] = beh[key][name]['comf']
    summary['tests'] = tests(summary, model)
    summary['transfer'] = transfer(summary, model)
    pts = [(k, beh[k][n], r['ds']) for k, runs in summary['approaches'].items() if k not in NOT_REPAIRED
           for n, r in runs.items()]
    for m in ('speed', 'still', 'planned', 'brake'):    # behaviour vs DS, repaired models
        correlate(summary['tests'], f'{m} vs DS', [k for k, _, _ in pts], [b[m] for _, b, _ in pts], [d for _, _, d in pts])

    # the cells of each approach, per objective as in the open-loop table; the original model is the reference
    def row(sc, ref, scale, key=None):
        if not sc:                                     # no finished run yet
            return ['--'] * len(COLUMNS)
        cells = []
        for m, fmt in COLUMNS:
            c = cell([s[m] for s in sc], fmt)
            if ref:                       # green: better than the original model, red: worse; darker: farther
                c = shade(round(st.mean(s[m] for s in sc), int(fmt[1])), ref[m], scale[m], True) + c
            cells.append(c)
        return cells

    summary['cells'] = {'Original': row(orig, None, None), 'runs': {'Original': len(orig)}}
    ref = {m: round(st.mean(s[m] for s in orig), int(fmt[1])) for m, fmt in COLUMNS} if orig else None
    # one colour scale per column for both models (rel_change): the largest relative change over all their approaches
    dists = {m: [rel_change(round(st.mean(s[m] for s in sc), int(fmt[1])), ref[m])
                 for _, entries in blocks for _, _, sc in entries if sc] for m, fmt in COLUMNS} if ref else None
    for other in other_summaries(model) if ref else ():
        o = other['approaches'].get('Original', {}).values()
        for m, fmt in COLUMNS if o else ():
            if any(m not in x for x in o):             # a summary written before the score existed
                continue
            r = round(st.mean(x[m] for x in o), int(fmt[1]))
            dists[m] += [rel_change(round(st.mean(x[m] for x in runs.values()), int(fmt[1])), r)
                         for key, runs in other['approaches'].items() if key != 'Original' and runs]
    scale = {m: max(d or [0]) for m, d in dists.items()} if ref else None
    for heading, entries in blocks:
        for label, key, sc in entries:
            summary['cells'][key] = row(sc, ref, scale, key)
            summary['cells']['runs'][key] = len(sc)
    path.write_text(json.dumps(summary, indent=1))
    print(f'summary with the table cells: {path}')


ABILITY_LABELS = {'Overtaking': 'Overtak.', 'Merging': 'Merging', 'Emergency_Brake': 'Em.\\ brake',
                  'Give_Way': 'Give way', 'Traffic_Signs': 'Signs'}


def abilities(summary, model):
    """{approach: {ability: {'routes', 'ds', 'sr', 'stopped', 'vehicle', 'lane'}}}: DS and SR (%) over the routes of
    each Bench2Drive ability, and the share (%) of drives that stop or get blocked, collide with a vehicle, or leave
    their lane, mean over the approach's runs; printed, and the DS written as the rows of tab:abilities (shaded
    as the results table: green (red) better (worse) than the original model, darker the farther)."""
    src = ABILITY_SCRIPT.read_text()
    start = src.index('Ability = {') + len('Ability = ')
    groups = {a: [k for k in summary['routes'] if summary['scenario'].get(k) in set(types)]
              for a, types in ast.literal_eval(src[start:src.index('\n}\n', start) + 2]).items()}
    share = lambda runs, rs, f: 100.0 * st.mean(st.mean(f(r, k) for k in rs) for r in runs.values())  # noqa: E731
    out = {key: {a: {'routes': len(rs),
                     'ds': st.mean(st.mean(r['route_ds'][k] for k in rs) for r in runs.values()),
                     'sr': share(runs, rs, lambda r, k: r['route_success'][k]),
                     'stopped': share(runs, rs, lambda r, k: r['route_status'][k] in STOPPED),
                     'vehicle': share(runs, rs, lambda r, k: 'collisions_vehicle' in r['route_infractions'][k]),
                     'lane': share(runs, rs, lambda r, k: 'outside_route_lanes' in r['route_infractions'][k])}
                 for a, rs in groups.items() if rs}
           for key, runs in summary['approaches'].items() if runs}
    for m in ('ds', 'sr', 'stopped', 'vehicle', 'lane'):
        print(f'{m.upper()} per ability ' + ' '.join(f'{a}({len(rs)})' for a, rs in groups.items()))
        for key, ab in out.items():
            print(f'  {key:12s}' + ''.join(f"{v[m]:8.1f}" for v in ab.values()))
    if 'Original' in out:                              # rows of tab:abilities
        ref = {a: round(v['ds'], 1) for a, v in out['Original'].items()}
        rows = [(heading, [(label, key) for key, label, _ in block if key in out]) for heading, block in model['blocks']]
        dists = {a: [rel_change(round(out[k][a]['ds'], 1), ref[a]) for _, b in rows for _, k in b] for a in ref}
        for other in other_summaries(model):            # one colour scale per column for both models
            ab = other.get('abilities', {})
            for a in ref if 'Original' in ab else ():
                dists[a] += [rel_change(round(v[a]['ds'], 1), round(ab['Original'][a]['ds'], 1))
                             for key, v in ab.items() if key != 'Original' and a in v]
        scale = {a: max(d or [0]) for a, d in dists.items()}
        lines = ['Approach & ' + ' & '.join(f"{ABILITY_LABELS[a]} ({out['Original'][a]['routes']})" for a in ref)
                 + ' \\\\', '\\midrule', '\\origModel & ' + ' & '.join(f'{v:.1f}' for v in ref.values()) + ' \\\\']
        for heading, b in rows:
            lines += ['\\midrule', f'\\multicolumn{{{len(ref) + 1}}}{{@{{}}l}}{{\\textit{{Objective {heading}}}}} \\\\']
            for label, k in b:
                if k.startswith('LoRA-R'):             # a light rule between repair of selected weights and fine-tuning, as in tab:openloop
                    lines.append('\\tbFamilyRule')
                lines.append(f'{label} & ' + ' & '.join(shade(round(out[k][a]['ds'], 1), ref[a], scale[a], True)
                                                       + f"{out[k][a]['ds']:.1f}" for a in ref) + ' \\\\')
        table = TABLES / f"closedloop_abilities{model['suffix'] or '_vad'}.tex"
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_text('% generated by trel/analysis/closedloop_table.py; do not edit by hand\n' + '\n'.join(lines) + '\n')
        print(f'ability table rows: {table}')
    return out


def comfort(route_dir):
    """Comf of a route (%), as tools/efficiency_smoothness_benchmark.py, from its metric_info.json; None for a route
    with no folder (the agent could not be set up) or fewer than 3 frames (cut off at once by a crash time limit),
    which the smoothing of the metric cannot handle."""
    if route_dir is None or not (Path(route_dir) / 'metric_info.json').exists():
        return None
    data = json.load(open(Path(route_dir) / 'metric_info.json'))
    if len(data) < 3:
        return None
    fields = ('acceleration', 'angular_velocity', 'forward_vector', 'right_vector', 'location', 'rotation')
    return 100.0 * seg_compute_comfort_metric(**{f: np.array([v[f] for v in data.values()]) for f in fields})


def run_behaviour(job):
    """(key, run, {'dir', 'speed', 'still', 'brake', 'planned', 'comf'}): means over the routes of one run (see the
    module docstring)."""
    key, name, run_dir, batch, saves, prev = job
    comf = st.mean(c for c in (comfort(next(iter(glob.glob(str(REPO / run_dir / 'g*' / s))), None))
                               for s in saves.values()) if c is not None)
    if prev:                                           # the rest is in the previous summary
        return key, name, {**prev, 'comf': comf}
    per = []
    for s in saves.values():                           # the folder of the scored attempt of each route
        d = next(iter(glob.glob(str(REPO / run_dir / 'g*' / s))), None)
        if d is None:
            continue
        frames = []
        for f in sorted(glob.glob(str(Path(d) / 'meta' / '*.json'))):
            try:
                m = json.load(open(f))
            except (OSError, ValueError):             # a log cut off when the run stopped
                continue
            frames.append((m['speed'], m['brake'], m.get('desired_speed', 0.0)))
        n = len(frames)
        while n > 0 and frames[n - 1][0] < 0.1:        # the final standstill of an unfinished route
            n -= 1
        frames = frames[:n] or frames
        if frames:
            per.append([st.mean(x[0] for x in frames), st.mean(x[0] < 0.1 for x in frames),
                        st.mean(x[1] > 0 for x in frames), st.mean(x[2] for x in frames)])
    return key, name, {'dir': run_dir, 'saves': saves, 'comf': comf, **{m: st.mean(v[i] for v in per) for i, m in
                                                        enumerate(('speed', 'still', 'brake', 'planned'))}}


def behaviour(summary, old):
    """{approach: {run: driving behaviour}}, reading only the runs that are not in old (the previous summary)."""
    out, jobs = {}, []
    for key, runs in summary['approaches'].items():
        for name, r in runs.items():
            prev = old.get(key, {}).get(name)
            prev = prev if prev and prev['dir'] == r['dir'] and prev.get('saves') == r['route_save'] else None
            if prev and 'comf' in prev:
                out.setdefault(key, {})[name] = prev
            else:                                      # a new run, or one without Comf (only that is read)
                jobs.append((key, name, r['dir'], set(summary['routes']), r['route_save'], prev))
    if jobs:
        print(f'reading the agent logs of {len(jobs)} runs ...', flush=True)
        with Pool(8) as pool:
            for key, name, b in pool.map(run_behaviour, jobs):
                out.setdefault(key, {})[name] = b
    for key, runs in out.items():
        mean = lambda m: st.mean(r[m] for r in runs.values())  # noqa: E731
        print(f"{key:12s} runs {len(runs)}  speed {mean('speed'):.2f} m/s  still {100 * mean('still'):.1f}%  "
              f"brake {100 * mean('brake'):.1f}%  planned {mean('planned'):.2f} m/s  Comf {mean('comf'):.1f}%")
    return out


# approach pairs of the per-run tests, as in the open-loop tests (openloop_table.TEST_PAIRS)
TEST_PAIRS = [('LGR', 'E2ERep'), ('RGR', 'RandomRep'), ('E2ERep', 'RandomRep'), ('LGR', 'RGR'),
              ('LoRA-R', 'E2ERep'), ('DenseGR', 'E2ERep'), ('LoRA-R', 'LGR'), ('DenseGR', 'LGR')]
OPENLOOP_METRICS = ['l2_3', 'tcol', 'repaired', 'broken', 'dev']   # dev: output deviation from the original model
CLOSEDLOOP_METRICS = {'ds': 'DS', 'sr': 'SR', 'eff': 'Eff', 'comf': 'Comf'}   # as in the conference version


def correlate(out, name, keys, x, y):
    """Spearman correlation of x and y, one value per repaired model of the approaches keys, over all models and
    without the random-weight controls; printed and stored in out."""
    for label, keep in (('', [True] * len(keys)), (', no controls', [not k.startswith(RANDOM_CONTROLS) for k in keys])):
        if sum(keep) >= 3:
            rho, p = spearmanr([a for a, k in zip(x, keep) if k], [b for b, k in zip(y, keep) if k])
            out[f'Spearman {name}{label}'] = {'rho': float(rho), 'p': float(p), 'models': sum(keep)}
            print(f'Spearman over {sum(keep)} models, {name}{label}: rho = {rho:+.2f}, p = {p:.4f}')


def openloop_points(summary, model):
    """[(approach, run, open-loop results, closed-loop run)] of the repaired models with both: run k of an approach
    in the closed loop drives the model of its open-loop run k."""
    ol = json.loads(model['openloop'].read_text())['techniques']
    out = []
    for key, runs in summary['approaches'].items():
        if key == CONTROL:
            continue
        by_run = {int(re.search(r'_(\d+)$', r['run'])[1]): r for r in ol.get(key, [])}
        for name, r in runs.items():
            k = int(re.search(r'(\d+)$', name)[1])
            if k in by_run:
                out.append((key, name, by_run[k], r))
    return out


COLLISIONS = ('collisions_vehicle', 'collisions_layout', 'collisions_pedestrian')   # layout: static objects


def failure(r, k):
    """How route k of run r fails: 'collision', 'unfinished' (no collision) or 'infraction' (completed, with an
    infraction other than min_speed); None for a success."""
    if r['route_success'][k]:
        return None
    if any(c in r['route_infractions'][k] for c in COLLISIONS):
        return 'collision'
    return 'infraction' if r['route_status'][k] in ('Completed', 'Perfect') else 'unfinished'


def transfer(summary, model):
    """Beyond the correlations: which open-loop gains carry over to the driving, and what changes on each route.
      both improve  the repaired models whose L2 error at 3 s and colliding inputs on the test set both fall below
                    those of the original model, and how many of them score below the lowest and the mean DS of the
                    original model's runs; also without the random-weight controls;
      routes        the routes of the original model by its runs: stable success (all runs succeed), stable failure
                    (none does), unstable; per run of an approach, the stable-success routes it fails ('lost', with
                    how they fail: failure()) and the stable-failure routes it passes ('gained'); mean per approach;
                    with what the car collides on the routes it breaks and on all routes (vehicle, layout, i.e.
                    static objects, pedestrian; a route may count for more than one);
                    the drives per route over all repaired runs ('per route': where the fixes and breaks fall);
                    and, as a check on the simulator alone, the same with the groups from all but one run of the
                    original model and the held-out run judged like a repaired model ('held-out original');
      cases         the routes that the original model passes in all runs and an approach (at least three runs)
                    fails in all, and the reverse, with how they fail.
    Descriptive, no tests; printed and returned."""
    ap, routes = summary['approaches'], summary['routes']
    orig = ap.get('Original', {})
    if not orig or not model['openloop'].exists():
        return {}
    out = {}
    ol_orig = json.loads(model['openloop'].read_text())['original']
    pts = openloop_points(summary, model)
    ds_orig = [r['ds'] for r in orig.values()]
    for label, keep in (('all', lambda k: True), ('no controls', lambda k: not k.startswith(RANDOM_CONTROLS))):
        sel = [(k, r['ds']) for k, _, o, r in pts if keep(k)]
        both = [(k, d) for k, _, o, r in pts if keep(k) and o['l2_3'] < ol_orig['l2_3'] and o['tcol'] < ol_orig['tcol']
                for d in [r['ds']]]
        out[f'both improve, {label}'] = b = {
            'models': len(sel), 'both': len(both),
            'below orig min': sum(d < min(ds_orig) for _, d in both),
            'below orig mean': sum(d < st.mean(ds_orig) for _, d in both),
            'approaches': sorted({k for k, _ in both})}
        print(f"both open-loop metrics improve ({label}): {b['both']} of {b['models']} models; DS below the original's "
              f"lowest run {b['below orig min']}, below its mean {b['below orig mean']}")

    succ = {k: sum(r['route_success'][k] for r in orig.values()) for k in routes}
    groups = {'stable success': [k for k in routes if succ[k] == len(orig)],
              'stable failure': [k for k in routes if succ[k] == 0]}
    groups['unstable'] = [k for k in routes if 0 < succ[k] < len(orig)]
    out['route groups'] = {g: len(v) for g, v in groups.items()}
    print('routes of the original model: ' + ', '.join(f'{g} {len(v)}' for g, v in groups.items()))
    out['routes'] = {}
    for key, runs in ap.items():
        if key == 'Original' or not runs:
            continue
        per = []
        for r in runs.values():
            lost = [failure(r, k) for k in groups['stable success'] if not r['route_success'][k]]
            broken = [k for k in groups['stable success'] if not r['route_success'][k]]
            per.append({'lost': len(lost), 'gained': sum(r['route_success'][k] for k in groups['stable failure']),
                        'unstable success': sum(r['route_success'][k] for k in groups['unstable']),
                        **{f'lost {f}': lost.count(f) for f in ('collision', 'unfinished', 'infraction')},
                        **{f'lost {c}': sum(c in r['route_infractions'][k] for k in broken) for c in COLLISIONS},
                        **{f'all {c}': sum(c in r['route_infractions'][k] for k in routes) for c in COLLISIONS}})
        out['routes'][key] = m = {c: st.mean(p[c] for p in per) for c in per[0]}
        print(f"{key:12s} runs {len(per)}  lost {m['lost']:.1f} (collision {m['lost collision']:.1f}, unfinished "
              f"{m['lost unfinished']:.1f}, infraction {m['lost infraction']:.1f})  gained {m['gained']:.1f}  "
              f"unstable passed {m['unstable success']:.1f} of {len(groups['unstable'])}")
    for key, m in out['routes'].items():
        print(f"{key:12s} broken with a collision with a vehicle {m['lost collisions_vehicle']:.1f}, the layout "
              f"{m['lost collisions_layout']:.1f}, a pedestrian {m['lost collisions_pedestrian']:.1f}; on all routes "
              + ', '.join(f"{c.split('_')[1]} {m['all ' + c]:.1f}" for c in COLLISIONS))
    ous = st.mean(sum(r['route_success'][k] for k in groups['unstable']) for r in orig.values())
    out['routes']['Original'] = {'unstable success': ous,
                                 **{f'all {c}': st.mean(sum(c in r['route_infractions'][k] for k in routes)
                                                        for r in orig.values()) for c in COLLISIONS}}
    print('Original     on all routes ' + ', '.join(f"{c.split('_')[1]} {out['routes']['Original']['all ' + c]:.1f}"
                                                    for c in COLLISIONS))
    print(f"Original     unstable passed {ous:.1f} of {len(groups['unstable'])}")

    # where the fixes and the breaks fall: drives per route over all repaired runs
    per_route = {'fixed': {k: 0 for k in groups['stable failure']}, 'broken': {k: 0 for k in groups['stable success']}}
    for key, runs in ap.items():
        for r in runs.values() if key not in NOT_REPAIRED else ():
            for k in groups['stable failure']:
                per_route['fixed'][k] += r['route_success'][k]
            for k in groups['stable success']:
                per_route['broken'][k] += not r['route_success'][k]
    out['per route'] = per_route
    for what, c in per_route.items():
        hit = sorted(((v, k) for k, v in c.items() if v), reverse=True)
        print(f"{what} drives per route: {sum(c.values())} on {len(hit)} of {len(c)} routes: "
              + ', '.join(f'{k} {v}' for v, k in hit))

    # how much of this the simulator alone gives: the groups from all runs of the original model but one, and the
    # held-out run judged like a repaired model; mean over the held-out runs (all repaired runs judged each time)
    held, rep = [], []
    for h in orig:
        rest = [r for n, r in orig.items() if n != h]
        ok = [k for k in routes if all(r['route_success'][k] for r in rest)]
        bad = [k for k in routes if not any(r['route_success'][k] for r in rest)]
        judge = lambda r: (sum(not r['route_success'][k] for k in ok), sum(r['route_success'][k] for k in bad))  # noqa: E731
        held.append(judge(orig[h]))
        rep += [judge(r) for key, runs in ap.items() if key not in NOT_REPAIRED for r in runs.values()]
    out['held-out original'] = h = {
        'original broken': st.mean(b for b, _ in held), 'original fixed': st.mean(f for _, f in held),
        'repaired broken': st.mean(b for b, _ in rep), 'repaired fixed': st.mean(f for _, f in rep)}
    print(f"held-out run of the original model: broken {h['original broken']:.2f}, fixed {h['original fixed']:.2f}; "
          f"repaired models: broken {h['repaired broken']:.2f}, fixed {h['repaired fixed']:.2f}")

    out['cases'] = cases = {}
    for key, runs in ap.items():
        if key == 'Original' or len(runs) < 3:
            continue
        for k in routes:
            fs = [failure(r, k) for r in runs.values()]
            if succ[k] == len(orig) and all(fs):
                cases.setdefault(k, {})[key] = 'lost: ' + '/'.join(sorted(set(fs)))
            elif succ[k] == 0 and not any(fs):
                cases.setdefault(k, {})[key] = 'gained'
    for k in sorted(cases, key=int):
        print(f"route {k} ({summary['scenario'][k]}, original passes {succ[k]}/{len(orig)}): "
              + ', '.join(f'{a} {v}' for a, v in cases[k].items()))

    # rows of tab:routes: per approach the mean over its runs of the routes lost (and of these with a collision),
    # gained and passed among the unstable ones
    n = {g: len(v) for g, v in groups.items()}
    lines = [f"& \\multicolumn{{5}}{{c}}{{Broken (of {n['stable success']})}} & Fixed & Unstable \\\\",
             '\\cmidrule(lr){2-6}',
             f"Approach & All & Collision & Vehicle & Static & Pedestrian & (of {n['stable failure']}) "
             f"& (of {n['unstable']}) \\\\", '\\midrule',
             f"\\origModel & -- & -- & -- & -- & -- & -- & {ous:.1f} \\\\"]
    for heading, block in [(f'Objective {h}', b) for h, b in model['blocks']] + [('No objective (control)', [model['control']])]:
        b = [(label, key) for key, label, _ in block if key in out['routes']]
        if not b:
            continue
        lines += ['\\midrule', f'\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{heading}}}}} \\\\']
        for label, key in b:
            if key.startswith('LoRA-R'):              # a light rule between repair of selected weights and fine-tuning, as in tab:openloop
                lines.append('\\tbFamilyRule')
            m = out['routes'][key]
            lines.append(f"{label} & {m['lost']:.1f} & {m['lost collision']:.1f} & "
                         + ' & '.join(f"{m['lost ' + c]:.1f}" for c in COLLISIONS)
                         + f" & {m['gained']:.1f} & {m['unstable success']:.1f} \\\\")
    table = TABLES / f"closedloop_routes{model['suffix'] or '_vad'}.tex"
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text('% generated by trel/analysis/closedloop_table.py; do not edit by hand\n' + '\n'.join(lines) + '\n')
    print(f'route table rows: {table}')
    return out


def tests(summary, model):
    """The tests of the module docstring on the summary; printed and returned."""
    ap = summary['approaches']
    out = {}
    orig = ap.get('Original', {})
    routes = summary['routes']
    mean_route = lambda runs: [st.mean(r['route_ds'][k] for r in runs.values()) for k in routes]  # noqa: E731
    for key, runs in ap.items():
        if key == 'Original' or not runs or not orig:
            continue
        out[f'{key} vs Original: route DS'] = t = per_route(mean_route(runs), mean_route(orig))
        print(f"{key:12s} vs Original, per route: higher {t['higher']}, lower {t['lower']}, equal {t['equal']}, "
              f"Wilcoxon p = {t['p']:.4f}")
    for name, p in holm({k: t['p'] for k, t in out.items() if not k.startswith(CONTROL)}).items():
        out[name]['p_holm'] = p                         # the family of the repair approaches, without the control
        print(f'{name}: Holm-corrected p = {p:.4f}')
    lk = model['loss_key']
    pairs = [(a + s, b + s) for s in ('', lk) for a, b in TEST_PAIRS] + \
            [(k + lk, k) for k, _, _ in model['blocks'][0][1]] + \
            [(k, 'Original') for _, block in model['blocks'] for k, _, _ in block] + \
            [('E2ERep', CONTROL), (CONTROL, 'Original')]     # once the original has enough runs (testable)
    for a, b in pairs:
        if testable(len(ap.get(a, {})), len(ap.get(b, {}))):
            out[f'{a} vs {b}: DS'] = t = compare([r['ds'] for r in ap[a].values()], [r['ds'] for r in ap[b].values()])
            print(f"{a + ' vs ' + b:28s} DS: p = {t['p']:.4f}, A12 = {t['A12']:.2f}"
                  + (f" ({t['strength']})" if t['strength'] else ''))
    # open loop vs closed loop, one point per repaired model (run k of the approach in both)
    if model['openloop'].exists():
        trip = openloop_points(summary, model)
        keys, pts = [k for k, _, _, _ in trip], [(o, r) for _, _, o, r in trip]
        if len(pts) >= 3:
            for m in [m for m in OPENLOOP_METRICS if all(m in o for o, _ in pts)]:
                for c, label in CLOSEDLOOP_METRICS.items():
                    correlate(out, f'{m} vs {label}', keys, [o[m] for o, _ in pts], [r[c] for _, r in pts])
    return out


if __name__ == '__main__':
    main()
