# 4B comparison losses for Slime

These callbacks accompany the QaRL, ACRL, and learner–sampler KL
[results](../../benchmarks/README.md#4b-learnersampler-kl-and-quantized-rl-baselines).
The runs used Qwen3-4B-Base, NVFP4 MLP projections, DAPO-Math-17K, 600 updates,
256 responses, one optimizer update per rollout, and a constant learning rate
of 1e-6. QaRL and ACRL used a 16,384-token response limit. The KL comparison
used 20,480 tokens.

Add this directory to the learner's PYTHONPATH and use the NVFP4 training
settings. The options below are for a direct Slime invocation. Replace the
original loss and TIS options, and omit --calculate-per-token-loss for
these response-level losses.

## QaRL TBPO

    --advantage-estimator gspo --eps-clip 3e-4 --eps-clip-high 4e-4
    --use-tis --tis-clip 2.0 --tis-clip-low 0.0
    --custom-tis-function-path qarl_slime.qarl_seq_tis_function
    --loss-type custom_loss --custom-loss-function-path qarl_slime.qarl_policy_loss

The trust band does not bind when each rollout gets one update and the
learner policy ratio is one at that update.

## ACRL

Set ACRL_GAMMA=0.65 and ACRL_STATE_DIR to a writable persistent directory
on the learner.

    --use-tis --tis-clip 3.0 --tis-clip-low 0.0
    --custom-tis-function-path acrl_slime.acrl_tis_function
    --loss-type custom_loss --custom-loss-function-path acrl_slime.acrl_policy_loss
    --rollout-data-postprocess-path acrl_slime.acrl_rollout_postprocess

## Direct learner–sampler KL

Set KL_BETA to 0.001, 0.01, or 0.04. Both the TIS loss and the KL term
use per-response means. The KL term uses all valid response tokens and
holds sampler log probabilities fixed.

    --use-tis --tis-clip 2.0 --tis-clip-low 0.0
    --loss-type custom_loss --custom-loss-function-path kl_slime.kl_custom_loss
    --rollout-data-postprocess-path infix_gp95_loss_paper5_v1.gp95_rollout_postprocess

The experiment requires the companion infix_gp95_loss_paper5_v1 module on
the learner's PYTHONPATH, with TRIAGE terms disabled and GP95_SEQNORM=0.
This release includes the KL callback. The companion module is external
to this repository.
