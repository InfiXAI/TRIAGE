# Paper correspondence and reproduction notes

How this repository maps to the accompanying paper, **TRIAGE: Direction-Aware
Mismatch Stabilization of Native NVFP4 Reinforcement Learning**.

## Implementation map

| Component | Entry point | Documentation |
|---|---|---|
| Gate | `_gate_weights` | [METHODS](METHODS.md) |
| Repair | `_scoped_repair_segment_delta`, `_one_sided_pseudo_huber` | [METHODS](METHODS.md) |
| Update normalization | `triage_rollout_postprocess`, `triage_custom_loss` | response-mean reduction below |
| Optional advantage balancing | `triage_group_recenter_reward_postprocess` | extra implementation option |
| Optional calibrated Gate | `triage_calibration.segment_weights` | [CALIBRATION](CALIBRATION.md) |

## Defaults and experiment settings

The launcher defaults to Q3 Gate, positive-advantage Repair from step 0,
and native GRPO advantages with recentering off. The main experiments use a
20,480-token response limit:

```bash
ROLLOUT_MAX_RESPONSE_LEN=20480 bash examples/train_triage.sh
```

Repair coefficient **0.015** and start index **0** match the reported
configuration. The code retains `beta = 0.022360679775` (equivalently √0.0005);
write-ups that round beta to 0.022 refer to the same value.

## Loss reduction

The implementation follows paper Eqs. 16--17: a Gate-weighted mean within each
response, followed by an equal mean over responses in the complete optimizer
update. The Slime adapter accumulates response counts across DP ranks and
micro-batches. Repair retains its global valid-segment mean.
The reported main experiments use the fixed-threshold Gate. The TRIAGE
configuration was selected on 4B and reused on 30B without retuning.

## Results and reproducibility

[benchmarks/results/paper.json](../benchmarks/results/paper.json) records the
evaluation and timing tables from the November 2026 revision, including the
30B reevaluation, both 4B ablation protocols, additional downstream benchmarks,
and learner–sampler KL. It also records the original timing and the review
response comparisons. See [benchmarks](../benchmarks/README.md) for the
generated tables and [assets/figures](../assets/figures/README.md) for figures.
The mismatch study and its data are indexed in
[CHARACTERIZATION](CHARACTERIZATION.md).

The step-300 ablations start from one full-TRIAGE checkpoint. The from-base
ablations start from a common base model. The Gate-only and Repair-only TRIAGE
ablations use TIS and disable the other component through
`TRIAGE_REPAIR_ENABLE=0` or `TRIAGE_GATE_ENABLE=0`, respectively.

The timing runs use Qwen3-30B-A3B-Base on 8×B300 with 20,480-token responses,
R3 capture off, and exclude evaluation and checkpoint saving; the reusable
training defaults differ. See [benchmark protocols](../benchmarks/README.md)
and [validation](VALIDATION.md).

## Naming migration

| Previous setting | Current setting |
|---|---|
| `TRIAGE_SEG_APPLY_SCOPE` | `TRIAGE_GATE_SCOPE` |
| `TRIAGE_SEG_GATE_SIZE` | `TRIAGE_GATE_SIZE` |
| Other `TRIAGE_SEG_*` | `TRIAGE_GATE_*` |
| `TRIAGE_ALIGN_GRAD_SCOPE` | `TRIAGE_REPAIR_SCOPE` |
| Other `TRIAGE_ALIGN_*` | `TRIAGE_REPAIR_*` |

Metrics use `triage_gate_*` and `triage_repair_*`. The calibration command is
`scripts/calibrate_gate.py`. Previously generated calibration profiles remain
loadable; new profiles use the Gate identifier. Update old launch environments;
unknown names are rejected. The old single-purpose 30B wrapper and activation
config have been removed; use `MODEL=qwen3-30B-A3B bash examples/train_triage.sh`.
