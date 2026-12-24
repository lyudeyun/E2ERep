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
each route, with the time and the speed of each frame (CASES).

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
        'titles': [
            r'(a) Objective $\mathit{fit}_{\mathit{ERC}}\,/\,\mathcal{L}_{\mathit{ERC}}$',
            r'(b) Objective $\mathcal{L}_{\mathit{VAD}}$',
        ],
    },
    'UniAD': {
        'suffix': '_uniad',
        'loss_suffix': '-U',
        'titles': [
            r'(a) Objective $\mathit{fit}_{\mathit{ERC}}\,/\,\mathcal{L}_{\mathit{ERC}}$',
            r'(b) Objective $\mathcal{L}_{\mathit{UniAD}}$',
        ],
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

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55), sharey=True,
                             gridspec_kw={'wspace': 0.10})

    # Y positions: Original at top with a small gap before the 6 repaired approaches
    ys = [0.0, 1.35, 2.35, 3.35, 4.35, 5.35, 6.35]
    ylabels = ['Original'] + APPROACHES
    bar_h = 0.68
    orig_completed = counts['Original']['comp_clean'] + counts['Original']['comp_inf']

    suffixes = ['', model_cfg['loss_suffix']]
    for ax, suf, title in zip(axes, suffixes, model_cfg['titles']):
        row_keys = ['Original'] + [a + suf for a in APPROACHES]
        for y, key in zip(ys, row_keys):
            if key not in counts:
                ax.text(n_routes / 2, y, 'running', ha='center', va='center',
                        fontsize=7, color='#888888', style='italic')
                continue
            left = 0.0
            for cat, label, fc, tcolor in CATEGORIES:
                val = counts[key][cat]
                ax.barh(y, val, left=left, height=bar_h, color=fc,
                        edgecolor='white', linewidth=0.8,
                        label=label if (ax is axes[0] and y == 0.0) else None)
                if val >= 3.8:
                    whole = key == 'Original' and all(float(v).is_integer() for v in counts[key].values())
                    txt = f'{val:.0f}' if whole else f'{val:.1f}'
                    ax.text(left + val / 2, y, txt, ha='center', va='center',
                            fontsize=6.5, color=tcolor, zorder=5,
                            bbox={'facecolor': fc, 'edgecolor': 'none', 'pad': 0.35})
                left += val

        # Divider below Original and vertical reference line at Original's completed routes
        ax.axhline(0.68, color='#cccccc', lw=0.6, ls=':')
        ax.axvline(orig_completed, color='#222222', lw=0.8, ls='--', zorder=4)

        ax.set_xlim(0, n_routes)
        ax.set_xticks([0, 11, 22, 33, 44])
        ax.set_xlabel('Mean routes (out of 44)')
        ax.set_title(title, fontsize=8.5, pad=5)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#444444')
        ax.tick_params(axis='y', length=0)

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(ylabels)
    axes[0].get_yticklabels()[0].set_fontweight('bold')
    axes[0].invert_yaxis()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(CATEGORIES), frameon=False,
               fontsize=7.3, handlelength=1.1, handletextpad=0.35,
               columnspacing=1.4, bbox_to_anchor=(0.5, 0.99))
    fig.subplots_adjust(top=0.81, bottom=0.18, left=0.11, right=0.99)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight')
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
                      markeredgecolor='white', markeredgewidth=0.4, label=k) for k, (c, m) in FAMILY.items()]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
              fontsize=7, handletextpad=0.15, columnspacing=1.4, labelspacing=0.25, borderaxespad=0.2)
    fig.savefig(out_path, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print(f'figure: {out_path}')


# fig:cases (VAD): front-camera frames of two routes, one row each: two frames of a run of the original model, then two
# of a run of a repaired model (fit_ERC / L_ERC). Per row: (route, scenario type, [(approach, run, frames, title)]).
# The frames (rgb_front, saved every 10 ticks of 20 Hz, i.e. every 0.5 s) were picked by eye: the moment before the
# critical event and the event itself.
CASES = [
    ('3255', 'ParkingCrossingPedestrian',
     [('Original', 'run1', (16, 17), 'Original: slows down for the pedestrian'),
      ('E2ERep', 'seed1', (22, 23), r'E2ERep$_{\mathit{ERC}}$: speeds up and hits the pedestrian')]),
    ('3575', 'InvadingTurn',
     [('Original', 'run3', (19, 20), 'Original: hits the invading vehicle'),
      ('LoRA-R', 'seed1', (18, 19), r'LoRA-R$_{\mathit{ERC}}$: passes the invading vehicle')]),
]
FRAME_S = 0.5     # seconds between two saved front-camera frames


def plot_cases(summary, out_path):
    """Two rows of front-camera frames, one per example route, with the time and speed of each frame."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'],
                         'mathtext.fontset': 'stix', 'font.size': 7.5, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(7.1, 2.95))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 0.06, 1, 1], wspace=0.03, hspace=0.42,
                          left=0.0, right=1.0, top=0.9, bottom=0.0)
    for row, (rid, scenario, runs) in enumerate(CASES):
        for pair, (key, run, frames, title) in enumerate(runs):
            info = summary['approaches'][key][run]
            rec = load_routes(info['dir'], {rid})[rid]
            folder = Path(glob.glob(str(REPO / info['dir'] / 'g*' / rec['save_name']))[0])
            axes = [fig.add_subplot(gs[row, 3 * pair + k]) for k in range(2)]
            for ax, fr in zip(axes, frames):
                ax.imshow(Image.open(folder / 'rgb_front' / f'{fr:04d}.jpg'))
                speed = json.loads((folder / 'meta' / f'{fr:04d}.json').read_text())['speed']
                ax.text(0.02, 0.04, f't = {fr * FRAME_S:.1f} s,  {speed:.1f} m/s', transform=ax.transAxes,
                        color='white', fontsize=6.8, va='bottom',
                        bbox={'facecolor': 'black', 'alpha': 0.55, 'edgecolor': 'none', 'pad': 1.2})
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color('#444444')
                    sp.set_linewidth(0.5)
            box0, box1 = axes[0].get_position(), axes[1].get_position()
            fig.text((box0.x0 + box1.x1) / 2, box0.y1 + 0.012, title, ha='center', va='bottom', fontsize=7.5)
        top = fig.axes[-1].get_position().y1
        fig.text(0.5, top + 0.075, f'({"ab"[row]}) Route {rid} ({scenario})', ha='center', va='bottom',
                 fontsize=8, fontweight='bold')
    fig.savefig(out_path, bbox_inches='tight', pad_inches=0.02, dpi=300)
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
