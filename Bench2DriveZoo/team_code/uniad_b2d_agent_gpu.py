"""Faster version of uniad_b2d_agent.py (UniadAgent) for closed-loop evaluation: same camera
resolution, each camera image processed on arrival, image pre-processing on the GPU
(see gpu_preproc.py). uniad_b2d_agent.py is unchanged.

The UniAD pipeline has no resize, so the model input is bit-identical to UniadAgent.
The inference is faster, too, with a bit-identical planned trajectory (speed_up); the code of UniAD is unchanged:
- the tracker checks its ~900 queries on the CPU, instead of waiting for the GPU at every condition;
- two results that the trajectory, by which the agent drives, does not depend on are not computed: the map masks,
  and the occupancy, which only the test-time collision optimisation uses (computed if use_col_optim is on).
"""
from types import MethodType

from Bench2DriveZoo.team_code.gpu_preproc import GpuPreprocMixin
from Bench2DriveZoo.team_code.uniad_b2d_agent import UniadAgent


def get_entry_point():
    return 'UniadAgentGPU'


def update_tracks(self, track_instances, iou_thre=None):
    """RuntimeTrackerBase.update without the IoU check (UniAD calls it with iou_thre=None), on Python lists: the
    GPU is read once."""
    assert iou_thre is None
    track_instances.disappear_time[track_instances.scores >= self.score_thresh] = 0
    ids, gone = track_instances.obj_idxes.tolist(), track_instances.disappear_time.tolist()
    new = (track_instances.scores >= self.score_thresh).tolist()
    low = (track_instances.scores < self.filter_score_thresh).tolist()
    for i in range(len(ids)):
        if ids[i] == -1 and new[i]:
            ids[i] = self.max_obj_id
            self.max_obj_id += 1
        elif ids[i] >= 0 and low[i]:
            gone[i] += 1
            if gone[i] >= self.miss_tolerance:
                ids[i] = -1
    track_instances.obj_idxes.copy_(track_instances.obj_idxes.new_tensor(ids))
    track_instances.disappear_time.copy_(track_instances.disappear_time.new_tensor(gone))


def speed_up(model):
    """The faster inference of the module docstring."""
    model.track_base.update = MethodType(update_tracks, model.track_base)
    # the motion head uses the queries of the map head, not its masks
    model.seg_head.get_bboxes = lambda *args, **kwargs: [None] * len(args[6])          # args[6]: img_metas
    if not model.planning_head.use_col_optim:
        model.occ_head.forward_test = lambda *args, **kwargs: {'seg_out': None}


class UniadAgentGPU(GpuPreprocMixin, UniadAgent):
    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        speed_up(self.model)
