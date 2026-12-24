"""Objective of the gradient-based techniques and the hard metrics everything is reported with.

L2 error e(x): as E2ERep (ArachnePyTorch._compute_l2_error_gpu of repair_vad / repair_uniad): the
planned trajectory (VAD: of the frame's command), cumulated to positions, against the expert's; mean
Euclidean distance over the 6 steps (3 s); for UniAD weighted by the expert's step mask, as its
evaluation does.
Collision, hard: as E2ERep (VADFrameCache / UniADFrameCache.collision): the ego box overlaps an
occupied cell at a step at which the expert's box does not.
Collision, soft: the same ego-box cells, but at their continuous grid positions; per step the
deepest intrusion max over cells of relu(m - d), where d is the bilinearly interpolated signed
distance to the obstacle boundary (negative inside an obstacle, so the penalty keeps growing and
has a gradient there), for the margins m of the model's own training loss (MARGINS), averaged with
their weights; summed over the steps at which the expert does not collide. A margin may be larger to
the sides than ahead and behind (VAD): the cells are then also taken shifted sideways by the difference.
VAD's planning loss (objective 'vad'): the loss VAD-base was trained with (VADHead.loss_planning,
weights and thresholds of adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py): L1 imitation of the expert's
offsets plus the collision, lane-boundary and lane-direction constraints, on the perception outputs
cached per frame (VAD.plan_loss_context, trel.repair.cache.attach_plan_ctx). vad_plan_terms gives
per-frame terms whose mean over a batch is VAD's loss on that batch.
UniAD's planning loss (objective 'uniad'): the loss of UniAD's planning head (PlanningHeadSingleMode.loss, weights
of adzoo/uniad/configs/stage2_e2e/base_e2e_b2d.py; UniAD paper, Eq. 15-16): the L2 error to the expert plus the
overlap of the ego box, enlarged by 0, 0.5 and 1 m, with the annotated boxes (trel.repair.cache.write_uniad_plan_ctx).
In the released code (mmcv/losses/planning_loss.py, the same in all versions of OpenDriveLab/UniAD) the overlap has
no gradient, because CollisionLoss.to_corners copies the planned position with torch.tensor. Here it has one, as the
paper defines the loss; its value is the same. uniad_plan_terms gives the per-frame terms.
"""
import math

import torch
from mmcv.models.vad_utils.plan_loss import segments_intersect
from repair_common.frame_cache import UniADFrameCache, uniad_plans

COLLISION_WEIGHT = 10.0   # as in fit_ERC (E2ERep's continuous2): one collision costs 10 m of L2

# Collision margins (m) and their weights, as in each model's training loss; (to the sides, ahead and behind,
# weight). UniAD: CollisionLoss with the ego box enlarged by 0, 0.5 and 1 m, weights 2.5, 1, 0.25
# (adzoo/uniad/configs/stage2_e2e/base_e2e_b2d.py). VAD: plan_col_loss, on the road users whose centre is within
# 3 m of the ego centre, penalises a lateral centre distance below 1.5 m and a longitudinal one below 3 m. Ahead
# and behind, a road user that close overlaps the ego (4.08 m long): margin 0. To the sides, the longitudinal term
# also penalises a road user next to the ego up to 3 m between the centres, 3 - 1.85 = 1.15 m between the boxes
# of two cars as wide as the ego (1.85 m): margin 1.15 m. The weights are normalised to sum to 1, so that
# COLLISION_WEIGHT sets the scale for both models.
VAD_EGO_W = 1.85
MARGINS = {'VAD': ((3.0 - VAD_EGO_W, 0.0, 1.0),),
           'UniAD': ((0.0, 0.0, 2.5), (0.5, 0.5, 1.0), (1.0, 1.0, 0.25))}

# VAD_base_e2e_b2d.py: loss_plan_reg L1 1.0, loss_plan_col 1.0 (x 1.5 m, y 3.0 m, agents within 3.0 m),
# loss_plan_bound 1.0 (dis_thresh 1.0 m), loss_plan_dir 0.5 (lanes within 2.0 m, static below 1.0 m)
VAD_W = {'reg': 1.0, 'col': 1.0, 'bound': 1.0, 'dir': 0.5}
VAD_COL_X, VAD_COL_Y, VAD_COL_NEAR = 1.5, 3.0, 3.0
VAD_BOUND_D, VAD_DIR_D, VAD_STATIC = 1.0, 2.0, 1.0
# base_e2e_b2d.py and CollisionLoss: the ego box (m), and (enlargement delta, weight) of the three overlap terms
UNIAD_EGO_W, UNIAD_EGO_L = 1.85, 4.084
UNIAD_COL = ((0.0, 2.5), (0.5, 1.0), (1.0, 0.25))
FAR = 1e6   # VAD's value for agents and map vectors a constraint ignores (also the cache's padding)


def plan_positions(pred, cmd, model='VAD'):
    """Decoder output -> (B, 6, 2) planned positions: VAD (B, 72), the plan of each frame's command;
    UniAD (B, 12), its one plan, in the x convention of its JSONs (frame_cache.uniad_plans)."""
    if model == 'UniAD':
        return uniad_plans(pred)
    p = pred.view(-1, 6, 6, 2)[torch.arange(pred.shape[0], device=pred.device), cmd.clamp(0, 5)]
    return torch.cumsum(p, dim=1)


def l2_error(plan, gt, mask=None):
    """(B,) mean distance over the steps; with UniAD's (B, 6, 2) step mask of zeros and ones. The gradient of
    vector_norm is 0 where the plan hits the expert exactly; that of sqrt would be NaN."""
    d = plan - gt
    return torch.linalg.vector_norm(d if mask is None else d * mask, dim=2).mean(1)


def step_mask(cache, idx):
    """The expert's step mask of the frames idx (UniAD), or None (VAD: all steps of its frames are valid)."""
    return cache.gt_mask[idx] if hasattr(cache, 'gt_mask') else None


def _bilinear(field, b, t, row, col):
    """field (N, 6, H, W); value at continuous pixel positions (row, col) of frame b, step t."""
    H, W = field.shape[-2:]
    y = row.clamp(0, H - 1)
    x = col.clamp(0, W - 1)
    y0 = y.detach().floor().clamp(max=H - 2).long()
    x0 = x.detach().floor().clamp(max=W - 2).long()
    wy, wx = y - y0, x - x0
    f = lambda yy, xx: field[b, t, yy, xx].float()  # noqa: E731
    return (f(y0, x0) * (1 - wy) * (1 - wx) + f(y0 + 1, x0) * wy * (1 - wx)
            + f(y0, x0 + 1) * (1 - wy) * wx + f(y0 + 1, x0 + 1) * wy * wx)


def margin_list(margins):
    """((side, front, weight), ...) from MARGINS-style entries, (m, weight) pairs or one margin."""
    if isinstance(margins, (int, float)):
        margins = ((float(margins), 1.0),)
    return tuple((float(m[0]), float(m[0]), float(m[1])) if len(m) == 2 else tuple(map(float, m)) for m in margins)


def soft_collision(cache, plan, idx, margins):
    """(B,) soft collision penalty of the planned positions `plan` of the frames `idx` of `cache`;
    margins: ((margin to the sides, ahead and behind, weight), ...) as MARGINS, (m, weight) pairs or one margin."""
    uniad = isinstance(cache, UniADFrameCache)
    if uniad:
        plan = plan * cache.flip                                                       # as UniADFrameCache._cells
    q = (plan[..., [1, 0]] / cache.dx).unsqueeze(2) + cache.footprint.float()       # (B, 6, K, 2)
    b = idx[:, None, None]
    t = torch.arange(plan.shape[1], device=plan.device)[None, :, None]
    weights, pen = 0.0, 0.0
    for side, front, w in margin_list(margins):
        # the part of a margin beyond the smaller one (to the sides or ahead and behind): the footprint shifted
        # by it both ways along that axis (rows: longitudinal, columns: lateral)
        m = min(side, front)
        shifts = [(0.0, 0.0)] + [(sr * (front - m) / float(cache.dx[0]), sc * (side - m) / float(cache.dx[1]))
                                 for sr in (-1, 0, 1) for sc in (-1, 0, 1)
                                 if (sr or sc) and (front > m or not sr) and (side > m or not sc)]
        qs = torch.cat([q + q.new_tensor(o) for o in shifts], dim=2)                   # (B, 6, K * S, 2)
        # the caches truncate (H - q0, q1) (VAD) or (q0, q1) (UniAD) to the cell index, so cell r spans
        # [r, r + 1): centre r + 0.5
        row = (qs[..., 0] if uniad else cache.bev_h - qs[..., 0]) - 0.5
        col = qs[..., 1] - 0.5
        d = _bilinear(cache.dist, b, t, row, col)                                      # (B, 6, K * S)
        pen = pen + w * torch.relu(m - d).amax(-1)
        weights += w
    return ((pen / weights) * (~cache.gt_occupied[idx]).float()).sum(1)


@torch.no_grad()
def hard_metrics(decoder, cache, batch=4096):
    """Per-frame L2 error (N,) and collision flag (N,) of the decoder on all frames of the cache."""
    l2, col = [], []
    for s in range(0, cache.n, batch):
        e = min(s + batch, cache.n)
        plan = plan_positions(decoder(cache.feats[s:e]), cache.cmd[s:e], cache.model)
        l2.append(l2_error(plan, cache.gt[s:e], step_mask(cache, slice(s, e))))
        col.append(cache.collision(plan, s, 6))
    return torch.cat(l2), torch.cat(col)


def summary(l2, col):
    """fit_ERC (sum of L2 + 10 per colliding frame, lower is better), fit_ER (sum of L2) and their parts."""
    return {'fit_erc': float(l2.double().sum() + COLLISION_WEIGHT * col.sum()), 'fit_er': float(l2.double().sum()),
            'mean_l2': float(l2.mean()),
            'collisions': int(col.sum()), 'frames': int(l2.numel())}


# ---- VAD's planning loss, vectorized (plan_loss.py loops over frames through Python lists) ----
# Each function returns VAD's unreduced loss for plans given as offsets (B, T, 2), the same values
# as plan_loss.py's plan_col_loss / plan_map_bound_loss / plan_map_dir_loss on the 1e6-padded
# context (checked against them, values and gradients, on perturbed plans of 9,672 selection frames).

def _atan2(y, x):
    """atan2 with a finite gradient at (0, 0), where its value 0 is kept (VAD's static or repeated points)."""
    zero = (y == 0) & (x == 0)
    return torch.atan2(torch.where(zero, torch.zeros_like(y), y), torch.where(zero, torch.ones_like(x), x))


def _nearest_vector(pos, vec):
    """For positions (B, T, 2) and vectors (B, V, P, 2): the nearest vector of each position (B, T, P, 2),
    nearest by its nearest point, and the distances of the positions to all points (B, T, V, P)."""
    d = torch.linalg.norm(pos[:, :, None, None, :] - vec[:, None], dim=-1)
    k = d.detach().amin(-1).argmin(-1)                                          # (B, T)
    b = torch.arange(vec.shape[0], device=vec.device)[:, None]
    return vec[b, k], d


def vad_col_loss(off, agents):
    """(B, T, 2): ego-agent constraint (plan_col_loss). agents (B, A, 2 + 2T): position and offsets."""
    B, T = off.shape[:2]
    pos = off.cumsum(1)
    tgt = agents[..., None, :2] + agents[..., 2:].view(B, -1, T, 2).cumsum(2)  # (B, A, T, 2)
    far = (torch.linalg.norm(pos[:, None] - tgt, dim=-1) > VAD_COL_NEAR)[..., None]
    tgt = torch.where(far, torch.full_like(tgt, FAR), tgt)
    near = (pos[:, None] - tgt).abs().amin(1)                                  # (B, T, 2): min over agents
    return torch.relu(torch.tensor([VAD_COL_X, VAD_COL_Y], device=off.device) - near)


def vad_bound_loss(off, bound):
    """(B, T): lane-boundary constraint (plan_map_bound_loss); 0 from the first step whose segment
    crosses the nearest boundary on."""
    B, T = off.shape[:2]
    pos = off.cumsum(1)
    start = torch.cat([torch.zeros_like(pos[:, :1]), pos[:, :-1]], 1)
    inst, d = _nearest_vector(pos, bound)                                       # (B, T, P, 2)
    P = inst.shape[2]
    cross = segments_intersect(start[:, :, None].expand(-1, -1, P - 1, -1).reshape(-1, 2),
                               pos[:, :, None].expand(-1, -1, P - 1, -1).reshape(-1, 2),
                               inst[:, :, :-1].reshape(-1, 2), inst[:, :, 1:].reshape(-1, 2))
    crossed = cross.view(B, T, P - 1).any(-1).cumsum(1) > 0
    loss = torch.relu(VAD_BOUND_D - d.flatten(2).amin(-1))
    return torch.where(crossed, torch.zeros_like(loss), loss)


def vad_dir_loss(off, div):
    """(B, T): lane-direction constraint (plan_map_dir_loss): |heading - direction of the nearest
    lane divider| (folded into [-pi/2, pi/2] as VAD does), 0 beyond 2 m from it or for a static plan."""
    pos = off.cumsum(1)
    static = torch.linalg.norm(pos[:, -1] - pos[:, 0], dim=-1) < VAD_STATIC       # (B,)
    inst, _ = _nearest_vector(pos, div)
    P = inst.shape[2]
    j = torch.linalg.norm(pos[:, :, None] - inst, dim=-1).detach().argmin(-1)    # (B, T)
    jn = torch.where(j == P - 1, torch.full_like(j, P - 2), j + 1)
    p0 = torch.gather(inst, 2, j[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
    p1 = torch.gather(inst, 2, jn[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
    step = torch.diff(pos, dim=1)
    yaw = _atan2(step[..., 1], step[..., 0])
    yaw = torch.cat([yaw, yaw[:, -1:]], 1)
    lane = _atan2(p1[..., 1] - p0[..., 1], p1[..., 0] - p0[..., 0])
    y = yaw - lane
    for cond, shift in ((lambda v: v > math.pi, -math.pi), (lambda v: v > math.pi / 2, -math.pi),
                        (lambda v: v < -math.pi, math.pi), (lambda v: v < -math.pi / 2, math.pi)):
        y = torch.where(cond(y), y + shift, y)                                   # VAD's folding, in its order
    off_lane = torch.linalg.norm(p0 - pos, dim=-1) > VAD_DIR_D
    y = torch.where(off_lane | static[:, None], torch.zeros_like(y), y)
    return y.abs()


def vad_plan_terms(pred, cache, idx):
    """Per-frame terms (B,) of VAD's planning loss for decoder outputs pred (B, 72) of the frames idx;
    each term's mean over frames is VAD's loss of that term on the batch (with its weight): the L1
    mean runs over the 6 command plans, of which only the frame's command counts, the constraints
    act on the plan of the frame's command. All 6 future steps of these frames are valid."""
    off = pred.view(-1, 6, 6, 2)
    own = off[torch.arange(off.shape[0], device=off.device), cache.cmd[idx].clamp(0, 5)]   # (B, T, 2)
    gt = cache.gt[idx]
    gt_off = torch.cat([gt[:, :1], torch.diff(gt, dim=1)], 1)
    return {'reg': VAD_W['reg'] * (own - gt_off).abs().sum((1, 2)) / off[0].numel(),
            'col': VAD_W['col'] * vad_col_loss(own, cache.ctx_agents[idx]).mean((1, 2)),
            'bound': VAD_W['bound'] * vad_bound_loss(own, cache.ctx_bound[idx]).mean(1),
            'dir': VAD_W['dir'] * vad_dir_loss(own, cache.ctx_div[idx]).mean(1)}


def uniad_plan_terms(pred, cache, idx):
    """Per-frame terms (B,) of UniAD's planning loss for decoder outputs pred (B, 12) of the frames idx: the L2
    error, and the overlap areas (m^2) of the axis-aligned bounds of the ego box (with the expert's heading) and of
    every annotated box, as CollisionLoss computes them, summed over the boxes and the 6 steps."""
    plan = uniad_plans(pred)
    centre = plan * cache.flip                                                  # (B, 6, 2), LiDAR frame
    c, s = torch.cos(cache.ctx_yaw[idx]).abs(), torch.sin(cache.ctx_yaw[idx]).abs()
    halves = []                                                                 # half extents of the ego's bounds
    for delta, _ in UNIAD_COL:
        w, l = (UNIAD_EGO_W + delta) / 2, (UNIAD_EGO_L + delta) / 2
        halves.append(torch.stack([c * w + s * l, s * w + c * l], -1))
    # only the boxes that the largest ego box overlaps can have an overlap area; few do
    boxes, at, reach = cache.ctx_boxes[idx], centre.detach(), halves[-1]        # boxes (B, 6, A, 4)
    up, low = (at + reach)[:, :, None], (at - reach)[:, :, None]
    b, k, a = ((up[..., 0] > boxes[..., 0]) & (up[..., 1] > boxes[..., 1])
               & (low[..., 0] < boxes[..., 2]) & (low[..., 1] < boxes[..., 3])).nonzero(as_tuple=True)
    lo, hi = boxes[b, k, a].split(2, dim=-1)
    col = torch.zeros(pred.shape[0], device=pred.device)
    for (_, weight), half in zip(UNIAD_COL, halves):
        side = torch.relu(torch.minimum((centre + half)[b, k], hi) - torch.maximum((centre - half)[b, k], lo))
        col = col.index_add(0, b, weight * side.prod(-1))
    return {'reg': l2_error(plan, cache.gt[idx], step_mask(cache, idx)), 'col': col}


def training_loss_terms(cache):
    """(name, per-frame terms) of the training loss whose context the cache holds (attach_plan_ctx), or None."""
    if hasattr(cache, 'ctx_boxes'):
        return 'uniad', uniad_plan_terms
    return ('vad', vad_plan_terms) if hasattr(cache, 'ctx_agents') else None


@torch.no_grad()
def training_loss(decoder, cache, batch=2048):
    """The model's training loss of the decoder on all frames of the cache (fit_vad or fit_uniad, mean over frames)
    and its terms (vad_* or uniad_*)."""
    name, plan_terms = training_loss_terms(cache)
    tot = {}
    for s in range(0, cache.n, batch):
        idx = torch.arange(s, min(s + batch, cache.n), device=cache.feats.device)
        for k, v in plan_terms(decoder(cache.feats[idx]), cache, idx).items():
            tot[k] = tot.get(k, 0.0) + float(v.double().sum())
    terms = {k: v / cache.n for k, v in tot.items()}
    return {f'fit_{name}': sum(terms.values()), **{f'{name}_{k}': v for k, v in terms.items()}}
