"""Frames for gradient-based repair of the planning MLP (VAD: ego_fut_decoder, UniAD: reg_branch), on the GPU.

Builds on repair_common.frame_cache.VADFrameCache / UniADFrameCache (decoder inputs, expert trajectories,
commands, occupancy grids and the expert's colliding steps, exactly as the E2ERep fitness
uses them) and adds, for the differentiable collision term, a signed distance field per frame
and step (signed_distance): positive outside obstacles, negative inside them, so that the soft
collision has a gradient towards free space also when the ego box is already inside an obstacle.

The training losses of the models need more than the baseline JSONs hold; it is stored in a plan context pack
next to the JSON (plan_ctx_path). VAD's pack is written by adzoo/vad/test.py. UniAD's pack holds the annotated
boxes around the ego at the six planning steps and the expert's heading (the inputs of its CollisionLoss):
  python trel/repair/cache.py <UniAD vadRule JSON> <info pkl of the same frames>
"""
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from repair_common.frame_cache import UniADFrameCache, VADFrameCache

DIST_CAP = 4.0   # m; only distances below the collision margin matter


def signed_distance(occ, cell):
    """Signed distance (m) of every cell centre of the occupancy grid `occ` (H, W bool) to the
    obstacle boundary: positive in free cells, negative in occupied ones, zero halfway between a
    free and an occupied neighbour. Only free space is capped (at DIST_CAP, far beyond any margin);
    inside an obstacle the distance is not clipped, so the penalty keeps a gradient at any depth."""
    if not occ.any():
        return np.full(occ.shape, DIST_CAP, dtype=np.float32)
    outside = ndimage.distance_transform_edt(~occ)     # free cells: distance to the nearest occupied cell
    if occ.all():                                      # no free cell: depth is not defined, keep a slope
        inside = np.indices(occ.shape).min(0) + 1.0
    else:
        inside = ndimage.distance_transform_edt(occ)   # occupied cells: distance to the nearest free cell
    sd = np.where(occ, -(inside - 0.5) * cell, np.minimum((outside - 0.5) * cell, DIST_CAP))
    return sd.astype(np.float32)


def clip_of(frame):
    """Clip name of a frame of build_frame_data_dict (from its occupancy path .../<clip>/<frame>.npz)."""
    return Path(frame['occ_path']).parent.name


def _frame_cache(fdd, device, model, resolve, dist=True):
    """Frame cache of `model` for the frames fdd, with .model, .clips and (dist) the signed distance fields .dist added."""
    if model == 'UniAD':
        from mmcv.models.dense_heads.planning_head_plugin import UniADPlanningMetric
        cache = UniADFrameCache(fdd, device, UniADPlanningMetric(), resolve)
    else:
        from mmcv.models.dense_heads.planning_head_plugin.metric_stp3 import PlanningMetric
        cache = VADFrameCache(fdd, device, PlanningMetric(), resolve)
    cache.model = model
    cache.clips = [clip_of(f) for f in cache.frames]
    if not dist:
        return cache
    cell = float(cache.dx[0])
    occ = cache.occ.cpu().numpy()
    field = np.empty(occ.shape, dtype=np.float16)
    for i in range(occ.shape[0]):
        for t in range(occ.shape[1]):
            field[i, t] = signed_distance(occ[i, t], cell)
    cache.dist = torch.from_numpy(field).to(device)
    return cache


def plan_ctx_path(json_path):
    """The plan context pack of a baseline JSON: <name>.json -> <name>.planctx.npz, next to it, rows in the order
    of the JSON (VAD: written by adzoo/vad/test.py --collect-data --plan-ctx-output; UniAD: write_uniad_plan_ctx)."""
    json_path = str(json_path)
    return Path((json_path[:-5] if json_path.endswith('.json') else json_path) + '.planctx.npz')


def write_uniad_plan_ctx(json_path, ann_file):
    """Writes the plan context pack of a UniAD vadRule JSON from the info pkl of its frames: per frame and planning
    step the annotated boxes (all classes, as in UniAD's training) as their axis-aligned bounds (x1, y1, x2, y2)
    in the current LiDAR frame, the form in which CollisionLoss.inter_bbox uses them, and the expert's heading.
    Built with the training code: get_ann_boxes_only, occ_get_transforms, get_ego_future_xy of the dataset and
    GenerateOccFlowLabels.reframe_boxes. Frames without a full expert future have no boxes."""
    import json
    import os
    from mmcv import Config
    from mmcv.datasets import build_dataset
    from mmcv.datasets.pipelines.occflow_label import GenerateOccFlowLabels
    records, ann_file = json.load(open(json_path)), os.path.abspath(ann_file)
    zoo, cwd = Path(__file__).resolve().parents[2] / 'Bench2DriveZoo', os.getcwd()
    os.chdir(zoo)                                                   # the paths of the config are relative to it
    cfg = Config.fromfile('adzoo/uniad/configs/stage2_e2e/base_e2e_b2d.py').data.test
    cfg.ann_file, cfg.test_mode, cfg.pipeline = ann_file, True, []
    cfg.pop('samples_per_gpu', None)                                # for the data loader, not the dataset
    ds = build_dataset(cfg)
    os.chdir(cwd)
    if len(ds.data_infos) != len(records):
        raise ValueError(f'{ann_file} has {len(ds.data_infos)} frames, {json_path} {len(records)}')
    s, steps = ds.sample_interval, 6
    yaw = np.zeros((len(records), steps), np.float32)
    boxes, count = [], np.zeros((len(records), steps), np.int64)
    for i, r in enumerate(records):
        if r['scene_token'] != ds.data_infos[i]['folder'] or r['frame_idx'] != ds.data_infos[i]['frame_idx']:
            raise ValueError(f'row {i}: {json_path} and {ann_file} hold different frames')
        if not r.get('fut_valid_flag'):
            continue
        expert = ds.get_ego_future_xy(i, s, steps)[0][0]            # (6, 3): x, y, heading
        yaw[i] = expert[:, 2]
        gt = np.asarray(r['ground_truth'], np.float64).reshape(steps, -1)[:, :2] * (-1, 1)   # the JSONs negate x
        if np.abs(gt - expert[:, :2]).max() > 1e-2:
            raise ValueError(f'row {i}: the expert trajectories differ')
        t = ds.occ_get_transforms([i + s * k for k in range(steps + 1)])
        frame = [dict(l2e_r=t['occ_l2e_r_mats'][k], l2e_t=t['occ_l2e_t_vecs'][k], e2g_r=t['occ_e2g_r_mats'][k],
                      e2g_t=t['occ_e2g_t_vecs'][k]) for k in range(steps + 1)]
        for k in range(steps):
            b = ds.get_ann_boxes_only(i + s * (k + 1))['gt_bboxes_3d']
            if len(b.tensor) == 0:
                continue
            c = GenerateOccFlowLabels.reframe_boxes(None, b, frame[0], frame[k + 1]).corners[:, [0, 3, 4, 7], :2].numpy()
            lo, hi = c.min(1), c.max(1)
            boxes.append(np.concatenate([lo, hi], 1).astype(np.float32))
            count[i, k] = len(lo)
    out = plan_ctx_path(json_path)
    np.savez_compressed(out, frame_idx=np.array([r['frame_idx'] for r in records]), yaw=yaw, count=count,
                        boxes=np.concatenate(boxes))
    print(f'{out}: {len(records)} frames, {count.sum()} boxes, at most {count.max()} per step')


def attach_plan_ctx(cache, keys, json_path):
    """Adds the inputs of the model's training loss to the cache, per frame and padded with boxes, agents or map
    vectors that the loss ignores. VAD, the perception outputs of its planning constraints: .ctx_agents (N, A, 14),
    .ctx_bound and .ctx_div (N, L, P, 2). UniAD: .ctx_boxes (N, 6, A, 4) and .ctx_yaw (N, 6) (write_uniad_plan_ctx).
    keys: the (batch_idx, frame_idx) of the cache's frames; batch_idx is the frame's row in the JSON."""
    from trel.repair.losses import FAR
    pack = np.load(plan_ctx_path(json_path))
    rows = np.array([k[0] for k in keys])
    if not np.array_equal(pack['frame_idx'][rows], np.array([k[1] for k in keys])):
        raise ValueError(f'{plan_ctx_path(json_path)} does not match the frames of {json_path}')
    if isinstance(cache, UniADFrameCache):
        count = pack['count'][rows]                                 # (N, 6)
        off = np.concatenate([[0], np.cumsum(pack['count'])])[:-1].reshape(pack['count'].shape)[rows]
        out = np.empty(count.shape + (count.max(), 4), np.float32)
        out[..., :2], out[..., 2:] = FAR, -FAR                      # an empty box: no overlap
        slot = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count.ravel(), count.ravel())
        n, k = np.divmod(np.repeat(np.arange(count.size), count.ravel()), count.shape[1])
        out[n, k, slot] = pack['boxes'][np.repeat(off.ravel(), count.ravel()) + slot]
        cache.ctx_boxes = torch.from_numpy(out).to(cache.feats.device)
        cache.ctx_yaw = torch.from_numpy(pack['yaw'][rows]).to(cache.feats.device)
        return cache
    for key in ('agents', 'bound', 'div'):
        data, off = pack[key], pack[key + '_off']
        count = off[rows + 1] - off[rows]
        out = np.full((len(rows), count.max() + 1) + data.shape[1:], FAR, dtype=np.float32)
        frame = np.repeat(np.arange(len(rows)), count)
        slot = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        out[frame, slot] = data[np.repeat(off[rows], count) + slot]
        setattr(cache, 'ctx_' + key, torch.from_numpy(out).to(cache.feats.device))
    return cache


def load_frames(json_path, device, model='VAD', dist=True):
    """The valid frames of a baseline JSON (UniAD: its vadRule JSON) as a cache with distance fields (dist; only
    the soft collision of L_ERC needs them, and they take most of the time and memory) and, when the JSON has a plan context pack, the context of the model's training loss
    (attach_plan_ctx). The frames are those of E2ERep's fitness (build_frame_data_dict of the model)."""
    if model == 'UniAD':
        from repair_uniad.methods.arachne.arachne_pytorch import _resolve_occ_path, build_frame_data_dict
    else:
        from repair_vad.methods.arachne.arachne_pytorch import _resolve_occ_path, build_frame_data_dict
    fdd = build_frame_data_dict(json_path)
    cache = _frame_cache(fdd, device, model, _resolve_occ_path, dist)
    if plan_ctx_path(json_path).exists():
        attach_plan_ctx(cache, list(fdd.keys()), json_path)
    return cache


if __name__ == '__main__':
    import sys
    write_uniad_plan_ctx(*sys.argv[1:])
