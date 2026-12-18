"""Learner-sampler KL penalty on top of the TRIAGE codebase's TIS loss (Gate/Repair off), for the 4B rebuttal.

    delta    = learner_logprob.float() - rollout_logprob.detach().float()
    kl_token = expm1(delta) - delta                      (>= 0, = 0 iff delta = 0)
    loss     = loss_tis + beta * reduce_valid(kl_token)

* learner_logprob: the differentiable current-policy log-prob that gp95_custom_loss itself computes (captured, not
  recomputed, so it is the same tensor/prefix the PG term uses). rollout_logprob: the sampler log-prob of this batch.
* all valid response tokens (loss_masks), no advantage / Gate / PG-clip masking, no TIS weight.
* reduce_valid = the same sum_of_sample_mean reducer the PG term uses in sequence-level mode
  (per-response token mean, summed over responses; slime applies the same DP / micro-batch scaling to both).
* NOT a KL to the reference model (that is slime's --use-kl-loss path, kept at coef 0 as in the baseline).
Env: KL_BETA (float, required).  KL_BETA=0 is exactly the TIS loss (+0 * finite term).
"""

from __future__ import annotations

import os

import torch


def kl_beta() -> float:
    v = os.environ.get("KL_BETA")
    if v is None or v == "":
        raise RuntimeError("KL_BETA must be set for kl_slime.kl_custom_loss")
    b = float(v)
    if not (b >= 0.0):
        raise ValueError(f"KL_BETA must be >= 0, got {b}")
    return b


def kl_token(learner_lp: torch.Tensor, rollout_lp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    delta = learner_lp.float() - rollout_lp.detach().float()
    return torch.expm1(delta) - delta, delta


def kl_custom_loss(args, batch, logits, sum_of_sample_mean):
    from slime.backends.megatron_utils import loss as L

    import infix_gp95_loss_paper5_v1 as G

    if getattr(args, "calculate_per_token_loss", False):
        raise RuntimeError("kl_custom_loss is wired for the sequence-level (per-response mean) reduction only")
    beta = kl_beta()
    captured = {}
    orig = L.get_log_probs_and_entropy

    def capture(*a, **k):
        out = orig(*a, **k)
        captured["lpe"] = out[1]
        return out

    L.get_log_probs_and_entropy = capture  # gp95 imports it from this module at call time
    try:
        out = G.gp95_custom_loss(args, batch, logits, sum_of_sample_mean)
    finally:
        L.get_log_probs_and_entropy = orig
    if "lpe" not in captured:
        raise RuntimeError("kl_custom_loss: failed to capture the learner log-probs")
    if len(out) != 2:
        raise RuntimeError("kl_custom_loss expects gp95's sequence-level (loss, metrics) return")
    loss, reported = out

    learner = torch.cat(captured["lpe"]["log_probs"], dim=0)
    rollout = torch.cat(batch["rollout_log_probs"], dim=0).to(learner.device)
    kl, delta = kl_token(learner, rollout)
    kl_loss = sum_of_sample_mean(kl)
    if not torch.isfinite(kl_loss):
        raise RuntimeError(f"kl_custom_loss: non-finite KL {kl_loss.item()}")
    loss = loss + beta * kl_loss.to(loss.dtype)
    reported = dict(reported)
    reported["ls_kl"] = kl_loss.detach()
    reported["ls_abs_delta"] = sum_of_sample_mean(delta.abs()).detach()
    reported["ls_kl_beta"] = sum_of_sample_mean(torch.full_like(kl, beta)).detach()
    reported["loss"] = loss.detach()
    return loss, reported
