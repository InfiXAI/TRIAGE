"""ACRL (arXiv 2607.24062) for slime: adaptive control of train/inference discrepancy.

Paper objective (Eq. 10-12), reproduced as written:
    weight_{i,t} = min(rho_{i,t}, C),  rho_{i,t} = (pi_old / mu)^alpha_i
    alpha_i      = gamma * sign(A_i) * (1 - Y_g / X)
    Y_g          = (1/G) sum_{i in g} (1/|a_i|) sum_t |pi_old - mu|      (probabilities, not log-probs)
    X            = the same statistic averaged over prompts, measured on the initial model.
ACRL replaces TIS: the weight multiplies the PPO-clipped token loss exactly where slime's TIS weight goes.

Wiring (no slime source edits):
  --rollout-data-postprocess-path acrl_slime.acrl_rollout_postprocess   computes alpha_i per sample (needs the
                                                                        whole prompt group -> all_gather over DP)
  --loss-type custom_loss --custom-loss-function-path acrl_slime.acrl_policy_loss
  --use-tis --custom-tis-function-path acrl_slime.acrl_tis_function --tis-clip C --tis-clip-low 0
Importing this module wraps model.get_batch so the per-sample "acrl_alpha" field reaches each micro-batch.

Env:
  ACRL_GAMMA      control strength (paper: 0.35 / 0.65; Qwen3 runs 0.65). Default 0.65.
  ACRL_X          fixed reference. Unset/"auto": X = mean group Y of the first rollout seen (initial weights),
                  persisted to ACRL_STATE_DIR/acrl_x.json so resumed segments reuse it.
  ACRL_STATE_DIR  where acrl_x.json lives (required when ACRL_X is auto).
  ACRL_ALPHA_MAX  optional |alpha| cap (paper has none; default unset = paper).
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import torch

ALPHA_KEY = "acrl_alpha"

_CUR_ALPHA: list[float] | None = None
_X: float | None = None


def _env_float(name: str, default: float | None) -> float | None:
    v = os.environ.get(name, "")
    if v == "" or v.lower() == "auto":
        return default
    return float(v)


# --------------------------------------------------------------------------------------------
# get_batch wrapper: forward acrl_alpha into the training micro-batch.
# --------------------------------------------------------------------------------------------
def _install_get_batch_hook() -> None:
    try:
        from slime.backends.megatron_utils import model as _model
    except Exception:  # CPU unit tests
        return
    if getattr(_model.get_batch, "_acrl_wrapped", False):
        return
    orig = _model.get_batch

    def get_batch(data_iterator, keys, *a, **kw):
        if "advantages" in keys and ALPHA_KEY not in keys:
            keys = list(keys) + [ALPHA_KEY]
        return orig(data_iterator, keys, *a, **kw)

    get_batch._acrl_wrapped = True
    _model.get_batch = get_batch


_install_get_batch_hook()


# --------------------------------------------------------------------------------------------
# Pure math (unit-tested on CPU).
# --------------------------------------------------------------------------------------------
def sample_discrepancy(old_lp: torch.Tensor, roll_lp: torch.Tensor, mask: torch.Tensor) -> float:
    """(1/|a_i|) sum_t |pi_old - mu| over valid response tokens."""
    m = mask.to(torch.float64)
    d = (old_lp.double().exp() - roll_lp.double().exp()).abs()
    n = float(m.sum())
    return float((d * m).sum() / n) if n > 0 else float("nan")


def group_y(entries: list[tuple[int, float]], n_per_group: int) -> dict[int, float]:
    """entries = [(sample_index, d_i)] gathered over all DP ranks -> {group_id: Y_g}."""
    groups: dict[int, list[float]] = {}
    for idx, d in entries:
        groups.setdefault(int(idx) // n_per_group, []).append(d)
    out = {}
    for g, ds in groups.items():
        if len(ds) != n_per_group:
            raise RuntimeError(f"ACRL: group {g} has {len(ds)} samples, expected {n_per_group}")
        vals = [x for x in ds if not math.isnan(x)]
        out[g] = sum(vals) / len(vals) if vals else float("nan")
    return out


def alpha_for(adv_sign: float, y: float, x: float, gamma: float, alpha_max: float | None) -> float:
    if math.isnan(y) or adv_sign == 0.0:
        return 0.0
    a = gamma * adv_sign * (1.0 - y / x)
    if alpha_max is not None:
        a = max(-alpha_max, min(alpha_max, a))
    return a


def acrl_weights(alpha_tok: torch.Tensor, old_lp: torch.Tensor, roll_lp: torch.Tensor, low: float, cap: float):
    """rho = (pi_old/mu)^alpha computed in log space, then min(rho, C) (and >= low, 0 by default)."""
    log_rho = alpha_tok * (old_lp - roll_lp)
    rho = torch.exp(log_rho.clamp(max=60.0))
    w = rho.clamp(min=low, max=cap)
    return rho, w


# --------------------------------------------------------------------------------------------
# slime callbacks
# --------------------------------------------------------------------------------------------
def _first_adv(adv: torch.Tensor, mask: torch.Tensor) -> float:
    adv = adv.reshape(-1)
    mask = mask.reshape(-1)[: adv.numel()]
    valid = adv[mask.bool()] if mask.numel() == adv.numel() else adv
    if valid.numel() == 0:
        return 0.0
    return float(valid[0])


def _resolve_x(rollout_id: int, ys: list[float]) -> float:
    global _X
    fixed = _env_float("ACRL_X", None)
    if fixed is not None:
        _X = fixed
        return _X
    if _X is not None:
        return _X
    state_dir = os.environ.get("ACRL_STATE_DIR")
    if not state_dir:
        raise RuntimeError("ACRL: set ACRL_X or ACRL_STATE_DIR")
    path = os.path.join(state_dir, "acrl_x.json")
    if os.path.exists(path):
        with open(path) as f:
            _X = float(json.load(f)["X"])
        return _X
    vals = [y for y in ys if not math.isnan(y)]
    _X = sum(vals) / len(vals)
    # Every rank computes the same value from the same gathered data; rank 0 persists it.
    try:
        import torch.distributed as dist

        writer = (not dist.is_initialized()) or dist.get_rank() == 0
    except Exception:
        writer = True
    if writer:
        os.makedirs(state_dir, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"X": _X, "rollout_id": rollout_id, "num_groups": len(vals)}, f)
        os.replace(tmp, path)
    return _X


def acrl_rollout_postprocess(args, rollout_id, rollout_data) -> None:
    gamma = _env_float("ACRL_GAMMA", 0.65)
    alpha_max = _env_float("ACRL_ALPHA_MAX", None)
    n = int(args.n_samples_per_prompt)
    if int(getattr(args, "context_parallel_size", 1)) != 1:
        raise RuntimeError("ACRL implementation assumes CP=1")
    old = rollout_data["log_probs"]
    roll = rollout_data["rollout_log_probs"]
    masks = rollout_data["loss_masks"]
    advs = rollout_data["advantages"]
    idxs = rollout_data["sample_indices"]

    local = []
    signs = []
    for i in range(len(old)):
        o = old[i].reshape(-1)
        r = roll[i].reshape(-1).to(o.device)
        m = masks[i].reshape(-1).to(o.device)[: o.numel()]
        local.append((int(idxs[i]), sample_discrepancy(o, r, m)))
        a = _first_adv(advs[i], masks[i])
        signs.append(0.0 if a == 0 else math.copysign(1.0, a))

    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        from megatron.core import mpu

        group = mpu.get_data_parallel_group_gloo(with_context_parallel=True)
        gathered = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(gathered, local, group=group)
        entries = [e for part in gathered for e in part]
    else:
        entries = local

    ys = group_y(entries, n)
    x = _resolve_x(rollout_id, list(ys.values()))

    alphas, y_local = [], []
    for (idx, _), s in zip(local, signs):
        y = ys[idx // n]
        y_local.append(y)
        alphas.append(alpha_for(s, y, x, gamma, alpha_max))
    rollout_data[ALPHA_KEY] = alphas
    # Logged by slime's log_rollout_data as per-sample means.
    rollout_data["acrl_y"] = y_local
    rollout_data["acrl_x"] = [x] * len(alphas)
    rollout_data["acrl_y_over_x"] = [y / x for y in y_local]
    rollout_data["acrl_abs_alpha"] = [abs(a) for a in alphas]


def acrl_policy_loss(args, batch, logits, sum_of_sample_mean):
    """slime's stock policy loss; only stashes this micro-batch's alphas for acrl_tis_function."""
    global _CUR_ALPHA
    from slime.backends.megatron_utils.loss import policy_loss_function

    alpha = batch.get(ALPHA_KEY)
    if alpha is None:
        raise RuntimeError("ACRL: acrl_alpha missing from batch (postprocess or get_batch hook not active)")
    _CUR_ALPHA = list(alpha)
    try:
        return policy_loss_function(args, batch, logits, sum_of_sample_mean)
    finally:
        _CUR_ALPHA = None


def acrl_tis_function(
    args,
    *,
    pg_loss: torch.Tensor,
    train_log_probs: list[torch.Tensor],
    rollout_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    **kwargs: Any,
):
    if _CUR_ALPHA is None or len(_CUR_ALPHA) != len(train_log_probs):
        raise RuntimeError("ACRL: alphas not aligned with micro-batch")
    old = torch.cat(train_log_probs, dim=0)
    roll = torch.cat(rollout_log_probs, dim=0).to(old.device)
    alpha_tok = torch.cat(
        [torch.full((t.numel(),), float(a), device=old.device, dtype=old.dtype) for t, a in zip(train_log_probs, _CUR_ALPHA)]
    )
    rho, w = acrl_weights(alpha_tok, old, roll, float(args.tis_clip_low), float(args.tis_clip))
    tis = torch.exp(old - roll)
    metrics = {
        "tis": tis.clone().detach(),
        "tis_abs": (tis - 1).abs().detach(),
        "tis_clipfrac": (w != rho).float().detach(),
        "acrl_rho": rho.detach(),
        "acrl_weight": w.detach(),
        "acrl_up_frac": (w > 1).float().detach(),
    }
    return pg_loss * w, loss_masks, metrics
