"""Outcome breakdown of the 44 closed-loop routes (Bench2Drive batch 1) for the paper (fig:outcomes).

Classifies every route of every finished run in closedloop_batch1_summary[_uniad].json into four mutually
exclusive outcomes, matching Bench2Drive's success-rate and status rules:
  1. Completed (clean)          status Completed/Perfect, no infraction other than min_speed_infractions
  2. Completed (infraction)     status Completed/Perfect, at least one other infraction
  3. Unfinished (no collision)  unfinished without collision: stopped (30 s still rule), blocked (60 s
                                vehicle_blocked) or timed out (200 s tick limit); the time-outs alone barely
                                vary across approaches (4.6 to 7.0 of 44 for VAD), so they are not split off
  4. Unfinished (collision)     unfinished with at least one vehicle, pedestrian or layout collision

Also the open-loop gains against the driving (fig:transfer): one point per repaired model with a finished run, its
change of the mean L2 error at 3 s on the test set relative to the original model against its driving score, filled
when it also has fewer colliding inputs than the original model; the band spans the original model's runs.

And two example routes (fig:cases, VAD): front-camera frames of a run of the original model and of a repaired model on
each route, with the speed of the car (CASES).

  python trel/analysis/closedloop_outcomes.py [--model VAD|UniAD]   (after closedloop_table.py, in b2d_zoo)
Outputs: ISSRE_2026_TRel_FT/figures/closedloop_outcomes_{vad,uniad}.pdf, closedloop_transfer_{vad,uniad}.pdf,
closedloop_cases_vad.pdf
"""
import argparse
import glob
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CL = REPO / 'trel/results/closed_loop'
# the folder of the paper, or trel/results/figures if it does not exist
FIG_DIR = (REPO / 'ISSRE_2026_TRel_FT' if (REPO / 'ISSRE_2026_TRel_FT').is_dir() else REPO / 'trel/results') / 'figures'

APPROACHES = ['E2ERep', 'RandomRep', 'LGR', 'RGR', 'LoRA-R', 'DenseGR']
NAMES = {'RandomRep': 'RandRep'}      # key in the saved results -> name in the paper, where they differ

CATEGORIES = [
    # (key, label, facecolor, textcolor) - muted palette, good to bad: navy to slate blue for completed,
    # warm stone for unfinished without collision, one terracotta accent for collision
    ('comp_clean',    'Completed (clean)',          '#23405c', '#ffffff'),
    ('comp_inf',      'Completed (infraction)',     '#8fa8bf', '#ffffff'),
    ('unf_nocol',     'Unfinished (no collision)',  '#dcd3c7', '#3b352d'),
    ('unf_col',       'Unfinished (collision)',     '#b0573f', '#ffffff'),
]

MODELS = {
    'VAD': {
        'suffix': '',
        'loss_suffix': '-V',
    },
    'UniAD': {
        'suffix': '_uniad',
        'loss_suffix': '-U',
    },
}


def load_routes(run_dir, batch):
    out = {}
    for f in glob.glob(str(REPO / run_dir / 'g*' / 'result.json')):
        for rec in json.load(open(f))['_checkpoint']['records']:
            rid = rec['route_id'].split('_')[1]
            if rid in batch:
                out[rid] = rec
    return out


def classify(rec):
    st = rec['status']
    inf = rec['infractions']
    has_col = bool(inf.get('collisions_vehicle')
                   or inf.get('collisions_pedestrian')
                   or inf.get('collisions_layout'))
    has_real_inf = any(v for k, v in inf.items() if k != 'min_speed_infractions')
    if st in ('Completed', 'Perfect'):
        return 'comp_clean' if not has_real_inf else 'comp_inf'
    return 'unf_col' if has_col else 'unf_nocol'


def mean_counts(summary, batch):
    """{approach_key: {category: mean_routes_over_runs}} for every approach with >= 1 finished run."""
    res = {}
    for key, runs in summary['approaches'].items():
        if not runs:
            continue
        cnt = Counter()
        for info in runs.values():
            for rec in load_routes(info['dir'], batch).values():
                cnt[classify(rec)] += 1
        n = len(runs)
        res[key] = {cat: cnt[cat] / n for cat, _, _, _ in CATEGORIES}
    return res


def plot(counts, model_cfg, out_path, n_routes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Liberation Serif', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8,
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'pdf.fonttype': 42,
    })

    # one column: the original model once, then the six approaches with either objective, as in fig:runs
    rows, starts, y = [(0.0, 'Original', 'Original')], [], 1.35
    for name, suffix in (('ERC', ''), ('TL', model_cfg['loss_suffix'])):
        starts.append((y, name))
        rows += [(y + i, a + suffix, NAMES.get(a, a)) for i, a in enumerate(APPROACHES)]
        y += len(APPROACHES) + 0.35
    orig_completed = counts['Original']['comp_clean'] + counts['Original']['comp_inf']

    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    fig.subplots_adjust(top=0.875, bottom=0.125, left=0.235, right=0.97)
    for y, key, _ in rows:
        if key not in counts:
            ax.text(n_routes / 2, y, 'running', ha='center', va='center', fontsize=6.5, color='#888888', style='italic')
            continue
        whole = key == 'Original' and all(float(v).is_integer() for v in counts[key].values())
        left = 0.0
        for cat, label, fc, tcolor in CATEGORIES:
            val = counts[key][cat]
            ax.barh(y, val, left=left, height=0.76, color=fc, edgecolor='white', linewidth=0.6,
                    label=label if key == 'Original' else None)
            if val >= 3.2:
                ax.text(left + val / 2, y - 0.02, f'{val:.0f}' if whole else f'{val:.1f}', ha='center', va='center_baseline',
                        fontsize=6, color=tcolor, zorder=5, bbox={'facecolor': fc, 'edgecolor': 'none', 'pad': 0.3})
            left += val

    # thin lines between the blocks, and the routes that the original model completes
    for y, name in starts:
        ax.axhline(y - 0.675, color='#cccccc', lw=0.5, ls=':')
        ax.text(-0.295, y, name, transform=ax.get_yaxis_transform(), fontsize=7.5, fontweight='bold', va='center')
    ax.axvline(orig_completed, color='#222222', lw=0.7, ls='--', zorder=4)
    ax.set_xlim(0, n_routes)
    ax.set_xticks([0, 11, 22, 33, 44])
    ax.tick_params(axis='x', labelsize=7, length=2.5, pad=2)
    ax.set_xlabel('Mean routes (out of 44)', fontsize=7.5, labelpad=2)
    ax.set_yticks([r[0] for r in rows], [r[2] for r in rows], fontsize=7.5)
    ax.get_yticklabels()[0].set_fontweight('bold')
    ax.tick_params(axis='y', length=0, pad=2)
    ax.set_ylim(rows[-1][0] + 0.6, -0.6)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#444444')
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False, fontsize=7, handlelength=1.1,
               handletextpad=0.4, columnspacing=1.6, labelspacing=0.25, borderaxespad=0, bbox_to_anchor=(0.56, 1.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f'figure: {out_path}')


# fig:transfer (one column, both objectives together), in the muted palette of fig:outcomes: colour by family
# (search navy, gradient descent on chosen weights terracotta, fine-tuning teal), marker by the pair member: localised weights or LoRA (circle), random weights or all
# planning-head weights (diamond)
FAMILY = {'E2ERep': ('#23405c', 'o'), 'RandomRep': ('#23405c', 'D'), 'LGR': ('#b0573f', 'o'),
          'RGR': ('#b0573f', 'D'), 'LoRA-R': ('#3f8a86', 'o'), 'DenseGR': ('#3f8a86', 'D')}


def plot_transfer(summary, model_name, model_cfg, out_path):
    """One column: all repaired models of both objectives in one panel (the tables split them by objective)."""
    import sys
    import statistics as st
    sys.path.insert(0, str(REPO))
    from trel.analysis.closedloop_table import MODELS as TABLE_MODELS, openloop_points
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    tm = TABLE_MODELS[model_name]
    ol_orig = json.loads(tm['openloop'].read_text())['original']
    ds_orig = [r['ds'] for r in summary['approaches']['Original'].values()]
    suf = model_cfg['loss_suffix']
    pts = [(key[:-len(suf)] if key.endswith(suf) else key, o, r) for key, _, o, r in openloop_points(summary, tm)]
    pts = [(k, 100 * (o['l2_3'] - ol_orig['l2_3']) / ol_orig['l2_3'], r['ds'],
            o['l2_3'] < ol_orig['l2_3'] and o['tcol'] < ol_orig['tcol']) for k, o, r in pts if k in FAMILY]
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'],
                         'mathtext.fontset': 'stix', 'font.size': 7.5, 'axes.linewidth': 0.6,
                         'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
                         'ytick.major.size': 2.5, 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    ax.axhspan(min(ds_orig), max(ds_orig), color='#e9e5df', lw=0, zorder=0)
    ax.axhline(st.mean(ds_orig), color='#222222', lw=0.7, ls='--', zorder=1)
    ax.axvline(0, color='#bbbbbb', lw=0.5, ls=':', zorder=1)
    xs = [x for _, x, _, _ in pts]
    ax.text(min(xs) - 0.4, st.mean(ds_orig) + 0.3, 'Original', fontsize=7, fontweight='bold', color='#222222',
            va='bottom')
    for k, x, ds, both in sorted(pts, key=lambda p: p[3]):     # hollow first, filled on top
        colour, marker = FAMILY[k]
        size = 18 if marker == 'o' else 13
        if both:
            ax.scatter(x, ds, s=size, marker=marker, facecolor=colour, edgecolor='white', linewidth=0.4, zorder=3)
        else:
            ax.scatter(x, ds, s=size * 0.8, marker=marker, facecolor='white', edgecolor=colour, linewidth=0.9, zorder=3)
    filled = [ds for _, _, ds, both in pts if both]      # models that improve both open-loop metrics
    ax.text(min(xs) - 0.3, min(ds for _, _, ds, _ in pts) + 0.2,
            f'Filled: {sum(d < min(ds_orig) for d in filled)} of {len(filled)}\nbelow the grey band',
            fontsize=6.8, color='#444444', va='bottom', linespacing=1.15)
    ax.set_xlim(min(xs) - 0.5, max(0.0, max(xs)) + 0.4)
    ax.set_xticks(range(-8, 1, 2))
    ax.set_xlabel('Change of L2 error at 3\u2009s on the test set (%)', labelpad=2)
    ax.set_ylabel('Driving score', labelpad=2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#444444')
    handles = [Line2D([], [], ls='', marker=m, markersize=4.2 if m == 'o' else 3.6, markerfacecolor=c,
                      markeredgecolor='white', markeredgewidth=0.4, label=NAMES.get(k, k)) for k, (c, m) in FAMILY.items()]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
              fontsize=7, handletextpad=0.15, columnspacing=1.4, labelspacing=0.25, borderaxespad=0.2)
    fig.savefig(out_path, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print(f'figure: {out_path}')


# fig:cases (VAD): front-camera frames of two routes in one column, laid out as in the ISSRE paper: per route a row of
# four consecutive frames of a run of the original model and one of a run of a repaired model (fit_ERC / L_ERC).
# (route, title, [(row label, approach, run, first frame)]). The frames (rgb_front, saved every 10 ticks of 20 Hz, i.e.
# every 0.5 s) were picked by eye around the critical event.
CASES = [
    ('3255', '(a) Route 3255: a pedestrian steps out between parked cars',
     [('Original', 'Original', 'run1', 16), (r'E2ERep$_{\mathit{ERC}}$', 'E2ERep', 'seed1', 20)]),
    ('3575', '(b) Route 3575: an oncoming vehicle invades the lane',
     [('Original', 'Original', 'run3', 18), (r'LoRA-R$_{\mathit{ERC}}$', 'LoRA-R', 'seed1', 17)]),
]
FRAME_S = 0.5     # seconds between two saved front-camera frames


def plot_cases(summary, out_path):
    """Front-camera frames of the routes of CASES: a row per run, time from left to right, with the speed of the car."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'],
                         'mathtext.fontset': 'stix', 'font.size': 7, 'pdf.fonttype': 42})
    # inches: page column, row labels, gaps, image size (16:9 without the top 15%), title and time label
    width, left, gap, title_h, time_h, n = 3.45, 0.13, 0.025, 0.16, 0.12, 4
    w = (width - left - (n - 1) * gap) / n
    h = w * 9 / 16 * 0.85
    height = len(CASES) * (title_h + 2 * h + gap) + time_h
    fig = plt.figure(figsize=(width, height))
    y = height
    for rid, title, runs in CASES:
        y -= title_h
        fig.text((left + width) / 2 / width, (y + 0.035) / height, title, ha='center', va='bottom', fontsize=7.2)
        for row, (label, key, run, first) in enumerate(runs):
            info = summary['approaches'][key][run]
            rec = load_routes(info['dir'], {rid})[rid]
            folder = Path(glob.glob(str(REPO / info['dir'] / 'g*' / rec['save_name']))[0])
            y -= h + gap * row
            fig.text(0.055 / width, (y + h / 2) / height, label, rotation=90, ha='center', va='center', fontsize=6.5)
            for k in range(n):
                fr = first + k
                ax = fig.add_axes([(left + k * (w + gap)) / width, y / height, w / width, h / height])
                im = Image.open(folder / 'rgb_front' / f'{fr:04d}.jpg')
                im = im.crop((0, round(0.15 * im.height), im.width, im.height))
                ax.imshow(im.resize((600, round(600 * im.height / im.width)), Image.LANCZOS), aspect='auto')
                speed = json.loads((folder / 'meta' / f'{fr:04d}.json').read_text())['speed']
                ax.text(0.025, 0.05, f'{speed:.1f} m/s', transform=ax.transAxes, color='white', fontsize=5.8, va='bottom',
                        bbox={'facecolor': 'black', 'alpha': 0.55, 'edgecolor': 'none', 'pad': 0.8})
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color('#444444')
                    sp.set_linewidth(0.4)
    for k in range(n):
        fig.text((left + k * (w + gap) + w / 2) / width, 0.0,
                 '$t$' if k == 0 else f'$t$ + {k * FRAME_S:g} s', ha='center', va='bottom', fontsize=7)
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    print(f'figure: {out_path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', choices=list(MODELS), default='VAD')
    args = ap.parse_args()
    cfg = MODELS[args.model]
    summary = json.loads((CL / f"closedloop_batch1_summary{cfg['suffix']}.json").read_text())
    batch = set(summary['routes'])
    counts = mean_counts(summary, batch)
    for k, v in counts.items():
        comp = v['comp_clean'] + v['comp_inf']
        print(f"{k:12s}  comp={comp:4.1f} (clean {v['comp_clean']:4.1f}, inf {v['comp_inf']:4.1f})  "
              f"unf_nocol={v['unf_nocol']:4.1f}  unf_col={v['unf_col']:4.1f}")
    out = FIG_DIR / f"closedloop_outcomes_{args.model.lower()}.pdf"
    plot(counts, cfg, out, len(batch))
    if 'Original' in summary['approaches'] and len(summary['approaches']) > 1:
        plot_transfer(summary, args.model, cfg, FIG_DIR / f"closedloop_transfer_{args.model.lower()}.pdf")
    if args.model == 'VAD':
        plot_cases(summary, FIG_DIR / 'closedloop_cases_vad.pdf')


if __name__ == '__main__':
    main()
