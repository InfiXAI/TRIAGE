"""QaRL TBPO (arXiv 2604.07853, Sec. 3.2 + Table 2) for slime.

Paper objective (sequence level, geometric-mean probabilities):
    r(θ)  = exp(mean_t[log π_θ − log π_old-learner])                  proximal ratio  (= slime GSPO ratio)
    w(θ)  = exp(mean_t[log π_old-learner − log π_old-sampler])        mismatch weight
    w̃     = TIS-style cap of w at c                                   (Table 2 seq_tis_imp_ratio_cap c = 2)
    r̃     = clip(r, 0, 1+ε_h)          if Â ≥ 0
            clip(r, 1−δ_l, 1+δ_h)      if Â < 0                        (negative dual clip, Ye et al. 2020)
    J     = E[ w̃ · r̃ · Â ]                                            responses outside the band get no gradient
Table 2: ε_h = 4e-4, seq_clip_ratio_low = 3e-4, δ_l = 3e-4, δ_h = 7e-4, c = 2.

Mapping onto slime (no slime source edits):
  --advantage-estimator gspo        sequence-level geometric-mean ratio r (same GRPO group-normalized Â as grpo)
  --eps-clip 3e-4 --eps-clip-high 4e-4
  dual clip c_dual = 1+δ_h on Â<0   slime's policy_loss_function never forwards eps_clip_c, so the custom loss
                                    rebinds compute_policy_loss with eps_clip_c for the duration of the call.
  --use-tis --custom-tis-function-path qarl_slime.qarl_seq_tis_function --tis-clip 2 --tis-clip-low 0
                                    sequence-level mismatch weight w̃ replaces slime's token-level TIS weight.
PPO-min + dual clip is exactly the paper's clip form: for Â≥0 the PPO lower bound never binds (r<1 keeps its
gradient, r>1+ε_h is constant), for Â<0 r<1−δ_l is constant (PPO) and r>1+δ_h is constant (dual clip).

Ambiguity: Eq. 5 prints clip(w, [−log c, log c]); Table 2 names it a "cap" and the text calls it TIS-style, so the
default is an upper cap only (QARL_SEQ_TIS_LOW=0). QARL_SEQ_TIS_LOW=sym gives the symmetric [1/c, c] reading.

Env: QARL_DUAL_CLIP_C (default 1.0007 = 1+δ_h), QARL_SEQ_TIS_LOW (default 0).
"""

from __future__ import annotations

import functools
import os
from typing import Any

import torch

DUAL_C_DEFAULT = 1.0 + 7e-4


def dual_clip_c() -> float:
    c = float(os.environ.get("QARL_DUAL_CLIP_C", DUAL_C_DEFAULT))
    if not c > 1.0:
        raise ValueError(f"QARL_DUAL_CLIP_C must be > 1, got {c}")
    return c


def seq_tis_low(cap: float) -> float:
    v = os.environ.get("QARL_SEQ_TIS_LOW", "0")
    return 1.0 / cap if v == "sym" else float(v)


# --------------------------------------------------------------------------------------------
# Pure math (CPU unit tests).
# --------------------------------------------------------------------------------------------
def seq_log_mismatch(old_lp: torch.Tensor, roll_lp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """mean_t (log π_old-learner − log π_old-sampler) over valid tokens (0-d tensor)."""
    m = mask.to(old_lp.dtype)
    return ((old_lp - roll_lp) * m).sum() / m.sum().clamp_min(1)


def seq_tis_weights(old_list, roll_list, mask_list, cap: float, low: float):
    """Per-token tensor where every token of response i carries clamp(w_i, low, cap); also returns raw w_i."""
    ws, wts = [], []
    for o, r, m in zip(old_list, roll_list, mask_list, strict=True):
        r = r.to(o.device)
        m = m.to(o.device)[: o.numel()]
        w = torch.exp(seq_log_mismatch(o, r, m))
        wc = w.clamp(min=low, max=cap)
        ws.append(w.expand_as(o))
        wts.append(wc.expand_as(o))
    return torch.cat(ws, 0), torch.cat(wts, 0)


def tbpo_reference(r: torch.Tensor, adv: torch.Tensor, w: torch.Tensor, eps_h: float, d_l: float, d_h: float):
    """Literal paper surrogate −w̃·r̃·Â (per response) for tests."""
    pos = r.clamp(0.0, 1 + eps_h)
    neg = r.clamp(1 - d_l, 1 + d_h)
    rt = torch.where(adv >= 0, pos, neg)
    return -(w * rt * adv)


# --------------------------------------------------------------------------------------------
# slime callbacks
# --------------------------------------------------------------------------------------------
def qarl_policy_loss(args, batch, logits, sum_of_sample_mean):
    """slime's stock policy loss with GSPO ratio + negative dual clip at 1+δ_h."""
    from slime.backends.megatron_utils import loss as L

    if args.advantage_estimator != "gspo":
        raise RuntimeError("QaRL TBPO needs --advantage-estimator gspo (sequence-level ratio)")
    if not args.use_tis or args.custom_tis_function_path != "qarl_slime.qarl_seq_tis_function":
        raise RuntimeError("QaRL TBPO needs --use-tis with qarl_slime.qarl_seq_tis_function")
    orig = L.compute_policy_loss
    L.compute_policy_loss = functools.partial(orig, eps_clip_c=dual_clip_c())
    try:
        return L.policy_loss_function(args, batch, logits, sum_of_sample_mean)
    finally:
        L.compute_policy_loss = orig


def qarl_seq_tis_function(
    args,
    *,
    pg_loss: torch.Tensor,
    train_log_probs: list[torch.Tensor],
    rollout_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    **kwargs: Any,
):
    if int(getattr(args, "context_parallel_size", 1)) != 1:
        raise RuntimeError("qarl_seq_tis_function assumes CP=1 (full responses per rank)")
    cap = float(args.tis_clip)
    low = seq_tis_low(cap)
    w, wc = seq_tis_weights(train_log_probs, rollout_log_probs, loss_masks, cap, low)
    tok = torch.exp(torch.cat(train_log_probs, 0) - torch.cat(rollout_log_probs, 0).to(pg_loss.device))
    metrics = {
        "tis": tok.clone().detach(),  # token ratio, same meaning as the other arms' "tis"
        "tis_abs": (tok - 1).abs().detach(),
        "tis_clipfrac": (wc != w).float().detach(),
        "qarl_seq_w": w.detach(),
        "qarl_seq_w_clamped": wc.detach(),
        "qarl_seq_w_capped_frac": (w > cap).float().detach(),
    }
    return pg_loss * wc.detach(), loss_masks, metrics
