# Figure assets

Use the PDF where available for a vector copy.

## Top-level figures

| Asset | Files | Shown in |
|---|---|---|
| `triage-overview` | `.png` / `.pdf` | Revised Figure 1. The NVFP4-only throughput bar comes from the original timing run. |
| `training-dynamics` | `.png` / `.pdf` | README results: entropy, reward, and learner–sampler gap over training |
| `ablation` | `.png` / `.pdf` | README results: Gate/Repair ablations branching from the step-300 checkpoint |
| `ablation-from-base` | `.png` | Revised Figure 6. 4B ablations from the base model. |
| `learner-sampler-kl` | `.pdf` | 4B training curves for three learner–sampler KL coefficients. |
| `qarl-acrl` | `.pdf` | 4B training curves comparing TRIAGE with QaRL and ACRL. |
| `rl-iteration-breakdown` | `.png` | Revised Figure 11. Natural-generation RL timings by stage and backend. |

## Characterization (`characterization/`)

Diagnostic figures from the mismatch characterization study; see
[docs/CHARACTERIZATION.md](../../docs/CHARACTERIZATION.md) for the full analysis
and [benchmarks/results/characterization/](../../benchmarks/results/characterization/)
for the underlying data.

| Asset | Contents |
|---|---|
| `directional-asymmetry.png` | Directional mass split and negative-tail depth across healthy → terminal windows |
| `segment-localization.png` | Concentration of amplifying-tail tokens in top segments; response means hiding local tails |
| `response-mean-distributions.png` | Per-response mean-gap magnitude distributions by window |
| `randomization-controls.png` | Observed local-structure statistics against matched null / expectation |
| `full-trajectory.png` | Full training trajectories with the analysis windows in context |

`assets/logo.svg` is the TRIAGE project logo.

Result tables elsewhere in the repository are generated from
[benchmarks/results](../../benchmarks/results) by `scripts/render_results.py`;
do not hand-edit generated blocks.
