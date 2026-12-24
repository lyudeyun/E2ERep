"""Training of the planning MLP (VAD: ego_fut_decoder, UniAD: reg_branch; the model of the frame caches)
with one gradient-based technique (techniques.py).

Objective (paper, Sec. Losses), the counterpart of E2ERep's fitness `objective`:
  erc  L_ERC = mean_x L2(x) + lambda_c * mean_x softColl(x)        (fitness fit_ERC; margins: losses.MARGINS)
  er   L_ER  = mean_x L2(x)                                        (fitness fit_ER)
  vad  L_VAD = VAD's planning loss, the loss VAD-base was trained with (losses.vad_plan_terms; VAD only):
       L1 imitation + agent collision + lane boundary + lane direction  (score fit_VAD = L_VAD)
  uniad  L_UniAD = UniAD's planning loss (losses.uniad_plan_terms; UniAD only): L2 error + overlap of the enlarged
       ego box with the annotated boxes, with a gradient  (score fit_UniAD = L_UniAD)
  [+ lambda_k * mean_{x in P} L2 between the plan and the original model's plan]
over the repair frames; P = repair frames the original model gets right (no collision,
L2 < mean - 0.5 std, E2ERep's split adv). Adam, full batch by default; with batch_size, each step
uses the next batch_size frames of a random order of the repair frames (seeded, reshuffled once
fewer than batch_size remain). Every eval_every steps the decoder is
scored on the model-selection frames with the hard fitness of the objective (fit_ERC: L2 + 10 per
colliding frame; fit_ER: L2; vad, uniad: the loss itself, mean over frames) and the best one is kept;
training stops after `patience` scores without improvement.

With `epochs`, the run instead follows the training of the released models (the configuration in their checkpoints):
AdamW with weight decay 0.01 (lgr, rgr: of the selected weights only), gradients clipped at norm 35, linear warm-up from a third of the
learning rate over 500 steps, then cosine decay to a thousandth of it at the end of the last epoch. It runs all
epochs, scores the decoder EVALS_PER_EPOCH times per epoch on the selection frames and keeps the best one.
"""
import math
import time
from dataclasses import dataclass
from typing import Optional

import torch

from trel.repair.losses import (COLLISION_WEIGHT, MARGINS, hard_metrics, l2_error, plan_positions, soft_collision, step_mask,
                                summary, training_loss, training_loss_terms)
from trel.repair.techniques import MODELS, plain_state, setup

# training of the released VAD and UniAD (optimizer, optimizer_config and lr_config in the checkpoints)
WEIGHT_DECAY, GRAD_CLIP, WARMUP_STEPS, WARMUP_RATIO, MIN_LR_RATIO = 0.01, 35.0, 500, 1 / 3, 1e-3
EVALS_PER_EPOCH = 20


def official_lr(lr, step, steps):
    """Learning rate of step 1..steps: cosine decay over all steps, scaled up linearly in the first WARMUP_STEPS
    (mmcv's CosineAnnealing with warmup='linear', by_epoch=False)."""
    i = step - 1
    cosine = lr * (MIN_LR_RATIO + 0.5 * (1 - MIN_LR_RATIO) * (1 + math.cos(math.pi * i / steps)))
    return cosine * (1 - (1 - i / WARMUP_STEPS) * (1 - WARMUP_RATIO)) if i < WARMUP_STEPS else cosine


@dataclass
class Hyper:
    """Hyperparameters of one training run."""
    lr: float = 1e-4
    steps: int = 20000             # a cap that early stopping on the selection frames should never reach
    eval_every: int = 10           # fine enough for lr 1e-2, whose best step can come within 50 steps
    patience: int = 50             # scores without improvement before stopping (500 steps)
    keep: float = 0.0              # lambda_k of the keep term (0 = no keep term)
    margins: Optional[tuple] = None  # ((margin to the sides, ahead and behind, weight), ...); None = the model's (losses.MARGINS)
    lambda_col: float = COLLISION_WEIGHT
    rank: Optional[int] = None     # LoRA rank (lora)
    objective: str = 'erc'         # counterpart of E2ERep's fitness: 'erc' or 'er' (no collision term); or the model's training loss, 'vad' or 'uniad'
    batch_size: Optional[int] = None  # frames per step (None = all repair frames, full batch)
    epochs: Optional[int] = None   # train as the released models for this many epochs (module docstring); steps, eval_every and patience are then unused


def metrics(decoder, cache, l2=None, col=None):
    """summary of the hard metrics of the decoder on the cache (l2, col: already computed), plus the
    model's training loss and its terms (fit_vad, vad_*; fit_uniad, uniad_*) when the cache has its context."""
    if l2 is None:
        l2, col = hard_metrics(decoder, cache)
    s = summary(l2, col)
    if training_loss_terms(cache):
        s.update(training_loss(decoder, cache))
    return s


def train(state_dict, technique, fit, sel, hyper, localized=None, seed=0, log=print):
    """Repair the decoder of state_dict on the frames `fit` (trel.repair.cache.load_frames), choosing
    the step by fit_ERC on `sel`. Returns the best decoder (eval mode) and a record of the run."""
    torch.manual_seed(seed)
    dev = fit.feats.device
    model = fit.model
    margins = hyper.margins or MARGINS[model]
    dec = MODELS[model]['load'](state_dict, dev)

    # original model: metrics, plans (keep term) and the frames it gets right
    l2_0, col_0 = hard_metrics(dec, fit)
    good = (~col_0) & (l2_0 < l2_0.mean() - 0.5 * l2_0.std())
    with torch.no_grad():
        plan_0 = plan_positions(dec(fit.feats), fit.cmd, model)
    if hyper.objective not in ('erc', 'er', 'vad', 'uniad'):
        raise ValueError(f'objective {hyper.objective}: only erc, er, vad and uniad have a gradient counterpart')
    own = hyper.objective in ('vad', 'uniad')            # the model's training loss
    if own and not all((training_loss_terms(c) or [None])[0] == hyper.objective for c in (fit, sel)):
        raise ValueError(f"objective {hyper.objective} needs its model and the plan context packs of the repair and "
                         "selection JSONs (trel.repair.cache.plan_ctx_path)")
    before = {'repair': metrics(dec, fit, l2_0, col_0), 'select': metrics(dec, sel)}

    params, n_trainable, entries = setup(dec, technique, model, localized=localized, rank=hyper.rank, seed=seed)
    if hyper.epochs:
        if not hyper.batch_size:
            raise ValueError('epochs needs a batch size')
        steps = hyper.epochs * (fit.n // hyper.batch_size)
        eval_every, patience = max(1, fit.n // hyper.batch_size // EVALS_PER_EPOCH), math.inf
        # AdamW decays p by lr * weight_decay * p before its step; for lgr and rgr this is done below, under the mask
        masked = technique in ('lgr', 'rgr')
        opt = torch.optim.AdamW(params, lr=hyper.lr, weight_decay=0.0 if masked else WEIGHT_DECAY)
    else:
        steps, eval_every, patience = hyper.steps, hyper.eval_every, hyper.patience
        opt = torch.optim.Adam(params, lr=hyper.lr)
    idx = torch.arange(fit.n, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    order, pos = None, 0
    score = 'fit_' + hyper.objective                     # hard fitness (vad, uniad: the loss) on the selection frames
    best = {'select_fit': before['select'][score], 'step': 0, 'state': plain_state(dec, model)}
    history, waited, t0 = [], 0, time.time()
    for step in range(1, steps + 1):
        dec.train()
        if hyper.batch_size:
            if order is None or pos + hyper.batch_size > fit.n:
                order, pos = torch.randperm(fit.n, generator=gen, device=dev), 0
            idx, pos = order[pos:pos + hyper.batch_size], pos + hyper.batch_size
        pred = dec(fit.feats[idx])
        plan = plan_positions(pred, fit.cmd[idx], model)
        if own:
            terms = {k: v.mean() for k, v in training_loss_terms(fit)[1](pred, fit, idx).items()}
            loss = sum(terms.values())
        else:
            l2 = l2_error(plan, fit.gt[idx], step_mask(fit, idx)).mean()
            col = soft_collision(fit, plan, idx, margins).mean() if hyper.objective == 'erc' else torch.zeros(())
            terms = {'l2': l2, 'soft_col': col}
            loss = l2 + hyper.lambda_col * col
        g = good[idx]
        keep = torch.linalg.norm(plan[g] - plan_0[idx][g], dim=2).mean() if hyper.keep > 0 and g.any() else None
        if keep is not None:
            loss = loss + hyper.keep * keep
        opt.zero_grad()
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in params if p.grad is not None):
            raise FloatingPointError(f'step {step}: the gradient is not finite (loss {loss.item()})')
        if hyper.epochs:
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            for group in opt.param_groups:
                group['lr'] = official_lr(hyper.lr, step, steps)
            if masked:
                with torch.no_grad():
                    for p in params:
                        p.mul_(1 - opt.param_groups[0]['lr'] * WEIGHT_DECAY * p.repair_mask)
        opt.step()
        if step % eval_every == 0 or step == steps:
            dec.eval()
            s = metrics(dec, sel)
            history.append({'step': step, 'loss': loss.item(), **{k: v.item() for k, v in terms.items()},
                            'keep': None if keep is None else keep.item(), 'select': s})
            log(f"  step {step:5d} loss {loss.item():.4f} ("
                + ', '.join(f'{k} {v.item():.4f}' for k, v in terms.items()) + ') | '
                f"select {score} {s[score]:.4f}, mean L2 {s['mean_l2']:.4f}, collisions {s['collisions']}")
            if s[score] < best['select_fit']:
                best = {'select_fit': s[score], 'step': step, 'state': plain_state(dec, model)}
                waited = 0
            else:
                waited += 1
                if waited >= patience:
                    break

    final = MODELS[model]['load']({MODELS[model]['prefix'] + n: v for n, v in best['state'].items()}, dev)
    after = {'repair': metrics(final, fit), 'select': metrics(final, sel)}
    record = {'n_trainable': n_trainable, 'trained_entries': entries,
              'n_keep_frames': int(good.sum()), 'best_step': best['step'],
              'seconds': round(time.time() - t0, 1), 'before': before, 'after': after, 'history': history}
    log(f"  best step {best['step']} ({record['seconds']} s): repair {before['repair']} -> {after['repair']}\n"
        f"  select {before['select']} -> {after['select']}")
    return final, record
