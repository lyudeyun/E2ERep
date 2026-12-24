"""The gradient-based techniques: which parameters of the planning MLP they train (VAD's ego_fut_decoder,
UniAD's planning_head.reg_branch).

  lgr    the weights localised by Arachne (E2ERep's localized_weights.json); all others fixed
  rgr    as many weights per target layer as lgr, drawn uniformly at random from all weights of the layer
         (no localisation of any kind; a drawn weight whose gradient stays zero does not move)
  lora   a rank-r update of the target layers (loralib, the LoRA authors' implementation), alpha = r
  dense  all weights and biases of the target layers

and the control (no objective, no training):

  randpert  random changes of the weights localised by a run of E2ERep: Gaussian noise on its localised entries,
            scaled per target layer to the norm of that run's weight change in the layer (randpert()); the
            random-vector control of Ilharco et al. (ICLR 2023, Sec. 3.1), restricted to the localised weights

The target layers are the hidden layers searched by E2ERep's fault localisation (VAD: two, UniAD: one;
MODELS). lgr/rgr train
the full weight matrices with the gradient masked to the selected entries (w.repair_mask); Adam without weight
decay then leaves the other entries exactly unchanged (training.py decays only the selected ones).
"""
import json

import loralib as lora
import torch

from repair_common.frame_cache import (UNIAD_DECODER_PREFIX, VAD_DECODER_PREFIX, load_uniad_decoder,
                                       load_vad_decoder)

# Per model: the planning MLP's key prefix in the checkpoint, its loader, the target layers and all its
# linear layers (indices in the nn.Sequential)
MODELS = {'VAD': {'prefix': VAD_DECODER_PREFIX, 'load': load_vad_decoder, 'target': (0, 2), 'linear': (0, 2, 4)},
          'UniAD': {'prefix': UNIAD_DECODER_PREFIX, 'load': load_uniad_decoder, 'target': (0,), 'linear': (0, 2)}}
TECHNIQUES = ('lgr', 'rgr', 'lora', 'dense')


def _masked(dec, entries, target):
    """Train only the weight entries {(layer index, i, j)} of the target layers."""
    params, n = [], 0
    for li in target:
        w = dec[li].weight
        mask = torch.zeros_like(w)
        for l, i, j in entries:
            if l == li:
                mask[i, j] = 1
        if mask.any():
            w.requires_grad_(True)
            w.register_hook(lambda g, m=mask: torch.where(m > 0, g, torch.zeros_like(g)))
            w.repair_mask = mask
            params.append(w)
            n += int(mask.sum())
    return params, n


def setup(dec, technique, model='VAD', localized=None, rank=None, seed=0):
    """Make the chosen parameters of `dec` (the planning MLP of `model`) trainable (in place). Returns
    (parameters for the optimiser, number of values that can change, the trained weight entries
    (layer, i, j) of lgr/rgr or None)."""
    target = MODELS[model]['target']
    for p in dec.parameters():
        p.requires_grad_(False)
    if technique in ('lgr', 'rgr'):
        weights = json.load(open(localized))['weights']
        entries = [(int(w['layer'].rsplit('.', 1)[1]), w['i'], w['j']) for w in weights]
        if technique == 'rgr':
            g = torch.Generator().manual_seed(seed)
            drawn = []
            for li in target:
                k = sum(1 for e in entries if e[0] == li)
                rows, cols = dec[li].weight.shape
                drawn += [(li, int(f) // cols, int(f) % cols) for f in torch.randperm(rows * cols, generator=g)[:k]]
            entries = drawn
        params, n = _masked(dec, entries, target)
        return params, n, entries
    if technique == 'lora':
        torch.manual_seed(seed)
        for li in target:
            old = dec[li]
            new = lora.Linear(old.in_features, old.out_features, r=rank, lora_alpha=rank).to(old.weight.device)
            new.weight.data.copy_(old.weight.data)
            new.bias.data.copy_(old.bias.data)
            dec[li] = new
        lora.mark_only_lora_as_trainable(dec)
        params = [p for p in dec.parameters() if p.requires_grad]
        return params, sum(p.numel() for p in params), None
    if technique == 'dense':
        params = [p for li in target for p in dec[li].parameters()]
    else:
        raise ValueError(f'unknown technique {technique}; one of {TECHNIQUES}')
    for p in params:
        p.requires_grad_(True)
    return params, sum(p.numel() for p in params), None


def plain_state(dec, model='VAD'):
    """State dict of the planning MLP with LoRA updates merged into the weights (keys without the prefix)."""
    dec.eval()                                   # loralib merges (alpha / r) B A into the weight on eval()
    return {f'{i}.{k}': dec[i].state_dict()[k].detach().clone()
            for i in MODELS[model]['linear'] for k in ('weight', 'bias')}


@torch.no_grad()
def plan_shift(dec, base_plans, cache, batch=4096):
    """Mean distance (m) between the planned waypoints of dec and base_plans (N, 6, 2) over the frames of the
    cache (VAD: the plan of each frame's command), averaged over the six waypoints and the frames."""
    from trel.repair.losses import plan_positions
    total = 0.0
    for s in range(0, cache.n, batch):
        e = min(s + batch, cache.n)
        p = plan_positions(dec(cache.feats[s:e]), cache.cmd[s:e], cache.model)
        total += float(torch.linalg.norm(p - base_plans[s:e], dim=-1).mean(1).sum())
    return total / cache.n


def randpert(base_state, repaired_state, entries, sel, model='VAD', seed=0, log=print):
    """RandPert: a random change of the weight entries (layer, i, j) that a run of E2ERep localised, whose repaired
    model is repaired_state. In each target layer, the change of these entries is drawn from N(0, I) (seeded) and
    scaled so that its L2 norm equals that of the run's change in the layer; no objective, no selection. Returns the
    perturbed decoder (eval mode) and a record, with the plan shift on the selection frames `sel` (reported only)."""
    dev = sel.feats.device
    load = MODELS[model]['load']
    base, rep = load(base_state, dev), load(repaired_state, dev)
    entries = sorted({tuple(int(x) for x in e) for e in entries})
    # the repaired model must differ from the original model only in these entries
    for li in MODELS[model]['linear']:
        diff = rep[li].weight.data != base[li].weight.data
        for l, i, j in entries:
            if l == li:
                diff[i, j] = False
        if diff.any() or (rep[li].bias.data != base[li].bias.data).any():
            raise ValueError(f'the repaired model changes layer {li} outside its localised entries')
    g = torch.Generator().manual_seed(seed)
    dec, layers = load(base_state, dev), {}
    for li in MODELS[model]['target']:
        idx = [(i, j) for l, i, j in entries if l == li]
        if not idx:
            continue
        rows = torch.tensor([i for i, _ in idx], device=dev)
        cols = torch.tensor([j for _, j in idx], device=dev)
        delta = rep[li].weight.data[rows, cols] - base[li].weight.data[rows, cols]
        norm = float(torch.linalg.norm(delta.double()))
        noise = torch.randn(len(idx), generator=g, dtype=torch.float64)
        change = (noise * norm / torch.linalg.norm(noise)).to(dev, dec[li].weight.dtype)
        dec[li].weight.data[rows, cols] += change
        layers[str(li)] = {'entries': len(idx), 'norm': norm, 'norm_randpert': float(torch.linalg.norm(change.double())),
                           'mean_abs_change': float(change.abs().mean()),
                           'mean_abs_change_repaired': float(delta.abs().mean())}
    dec.eval()

    from trel.repair.losses import plan_positions
    with torch.no_grad():
        base_plans = torch.cat([plan_positions(base(sel.feats[s:s + 4096]), sel.cmd[s:s + 4096], model)
                                for s in range(0, sel.n, 4096)])
    shift, target = plan_shift(dec, base_plans, sel), plan_shift(rep, base_plans, sel)
    n = sum(v['entries'] for v in layers.values())
    log(f'  randpert: {n} entries in {len(layers)} layers, '
        + ', '.join(f'layer {li} norm {v["norm"]:.4f}' for li, v in layers.items())
        + f'; plan shift on the selection frames {shift:.4f} m (repaired model {target:.4f} m)')
    return dec, {'n_entries': n, 'layers': layers, 'plan_shift': shift, 'plan_shift_repaired': target}
