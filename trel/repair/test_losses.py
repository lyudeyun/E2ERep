"""Checks of the soft collision (losses.soft_collision on cache.signed_distance), without data files.

  python trel/repair/test_losses.py

A 40 x 40-cell obstacle (20 m x 20 m) in a 200 x 200 grid of 0.5 m cells; a one-cell ego box.
The penalty must be 0 far away, between 0 and the margin near the obstacle, above the margin
inside it and growing with the depth, and a gradient step must move a plan inside or near the
obstacle towards free space (lower penalty), also deeper than any distance cap (more than 4 m
from free space). The gradient vanishes only on the obstacle's medial axis, where the nearest
free space lies in two directions at once (e.g. on the diagonals of the square)."""
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'Bench2DriveZoo')]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from trel.repair.cache import signed_distance  # noqa: E402
from trel.repair.losses import soft_collision  # noqa: E402

CELL, H, MARGIN = 0.5, 200, 1.0


def grid_cache():
    occ = np.zeros((H, H), bool)
    occ[80:120, 80:120] = True
    dist = torch.from_numpy(np.stack([signed_distance(occ, CELL)] * 6))[None]
    return SimpleNamespace(dx=torch.tensor([CELL, CELL]), footprint=torch.zeros(1, 2, dtype=torch.float64),
                           bev_h=H, dist=dist, gt_occupied=torch.zeros(1, 6, dtype=torch.bool)), occ


def plan_at(row, col):
    """Plan whose six positions all lie at the centre of grid cell (row, col)."""
    y = (H - row - 0.5) * CELL          # inverse of soft_collision's cell mapping
    x = (col + 0.5) * CELL
    return torch.tensor([[[x, y]] * 6], dtype=torch.float32, requires_grad=True)


def penalty_and_step(cache, row, col, lr=0.05):
    plan = plan_at(row, col)
    pen = soft_collision(cache, plan, torch.tensor([0]), MARGIN)
    pen.sum().backward()
    with torch.no_grad():
        after = soft_collision(cache, plan - lr * plan.grad, torch.tensor([0]), MARGIN)
    return pen.item(), after.item(), plan.grad.norm().item()


def main():
    cache, occ = grid_cache()
    sd = signed_distance(occ, CELL)
    assert sd[100, 100] < 0 < sd[100, 125], 'signed distance must be negative inside, positive outside'
    assert abs(sd[100, 120] - 0.25) < 1e-6 and abs(sd[100, 119] + 0.25) < 1e-6, 'boundary halfway between cells'
    assert sd[100, 100] < -4.0, 'no cap inside an obstacle'
    cases = {'far': (100, 160), 'near (1 cell out)': (100, 121), 'edge (inside)': (100, 119),
             'deep (5 cells in)': (100, 114), 'deeper (8 cells in)': (97, 111),
             'beyond the cap (12 cells in)': (95, 107), 'beyond the cap (15 cells in)': (99, 104)}
    res = {k: penalty_and_step(cache, *rc) for k, rc in cases.items()}
    for k, (p, a, g) in res.items():
        print(f'{k:30s} penalty {p:6.3f} -> {a:6.3f} after one step, |grad| {g:.3f}')
    per_step = {k: v[0] / 6 for k, v in res.items()}
    assert per_step['far'] == 0 and res['far'][2] == 0, 'no penalty and no gradient far away'
    assert 0 < per_step['near (1 cell out)'] < MARGIN, 'near the obstacle: between 0 and the margin'
    assert MARGIN < per_step['edge (inside)'] < per_step['deep (5 cells in)'] < per_step['deeper (8 cells in)'] \
        < per_step['beyond the cap (12 cells in)'] < per_step['beyond the cap (15 cells in)'], \
        'inside: above the margin and growing with the depth'
    for k in ('near (1 cell out)', 'edge (inside)', 'deep (5 cells in)', 'deeper (8 cells in)',
              'beyond the cap (12 cells in)', 'beyond the cap (15 cells in)'):
        assert res[k][2] > 0 and res[k][1] < res[k][0], f'{k}: a gradient step must lower the penalty'
    print('all checks passed')


if __name__ == '__main__':
    main()
