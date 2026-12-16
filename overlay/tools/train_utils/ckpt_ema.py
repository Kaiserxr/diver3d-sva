"""Exponential moving average (EMA) of the model weights. Off unless OPTIMIZATION.EMA_DECAY > 0.

Why: the val score of one run jumps by up to 0.08 AP3D@0.35 between neighbouring epochs
(docs/RESULTS.md, protocol tests). An average of the weights over the last ~1/(1 - decay) steps is
smoother and usually a little better; APC_TDC uses decay 0.999.

How it is wired in (scripts/setup_openpcdet.sh, patch [3h]):
  - train_utils.train_one_epoch calls update(model, decay) after every optimizer step.
  - train_utils.checkpoint_state calls wrap_state(model, state): with EMA on, the checkpoint's
    'model_state' holds the EMA weights, so evaluation (which loads 'model_state') scores the EMA
    model with no other change. The raw weights go to 'model_state_raw' for resuming.
  - Detector3DTemplate.load_params_with_optimizer (resume) loads 'model_state_raw' into the model
    and puts the EMA back from 'model_state' (inline in the patch: pcdet cannot import tools/).
ckpt_slim drops 'model_state_raw' together with the optimizer state, from every checkpoint but the
newest: only resuming needs either.

The EMA lives as a plain dict on the model (model._ema_state), so it is not part of state_dict()
and old checkpoints, configs and evaluation are untouched.
"""
import torch


def _bare(model):
    return model.module if hasattr(model, 'module') else model


@torch.no_grad()
def update(model, decay):
    if not decay:
        return
    m = _bare(model)
    state = m.state_dict()
    ema = getattr(m, '_ema_state', None)
    if ema is None:
        m._ema_state = {k: v.detach().clone() for k, v in state.items()}
        m._ema_updates = 0
        return
    m._ema_updates = n = getattr(m, '_ema_updates', 0) + 1
    d = min(decay, (1 + n) / (10 + n))          # short warm-up: early on, follow the model closely
    for k, v in state.items():
        e = ema[k]
        if v.dtype.is_floating_point:
            e.mul_(d).add_(v.detach().to(e.dtype), alpha=1 - d)
        else:
            e.copy_(v)                              # e.g. BatchNorm's num_batches_tracked


def wrap_state(model, state):
    """Called with checkpoint_state()'s dict; swaps in the EMA weights when EMA is on."""
    m = _bare(model) if model is not None else None
    ema = getattr(m, '_ema_state', None) if m is not None else None
    if ema is None:
        return state
    state['model_state_raw'] = state['model_state']
    state['model_state'] = {k: v.detach().cpu().clone() for k, v in ema.items()}
    state['ema_updates'] = getattr(m, '_ema_updates', 0)
    return state

