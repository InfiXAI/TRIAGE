#!/usr/bin/env python3
"""Update or check the generated result tables in benchmarks/README.md.

The block between the GENERATED RESULTS markers is rendered from
benchmarks/results/paper.json. Run without arguments to rewrite it, or with
--check to fail when the committed tables have drifted from the JSON.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "benchmarks" / "README.md"
START, END = "<!-- BEGIN GENERATED RESULTS -->", "<!-- END GENERATED RESULTS -->"
MATH_COLUMNS = ("AIME24", "AIME25", "MATH500", "AMC23", "GSM8K", "Avg.")


def score_table(columns, rows, label_columns):
    header = "| " + " | ".join(columns) + " |\n"
    alignments = ["---"] * label_columns + ["---:"] * (len(columns) - label_columns)
    table = header + "| " + " | ".join(alignments) + " |\n"
    for row in rows:
        labels = [str(value) for value in row[:label_columns]]
        values = [f"{value:.2f}" for value in row[label_columns:]]
        table += "| " + " | ".join(labels + values) + " |\n"
    return table


def results():
    data = json.loads((ROOT / "benchmarks/results/paper.json").read_text())
    natgen = data["natural_generation"]
    overhead = data["learner_overhead"]

    text = "### Mathematical reasoning\n\n"
    text += ("Independent final-checkpoint evaluation: six sampled responses per problem, "
             "temperature 0.7, top-p 1.0, thinking enabled, 20,480-token output limit; the "
             "metric is mean sample accuracy. Averages are arithmetic means across the five "
             "benchmarks. Machine-readable values: [results/paper.json](results/paper.json).\n\n")
    text += "| Model | Setting | Step | AIME24 | AIME25 | MATH500 | AMC23 | GSM8K | Avg. |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n"
    for row in data["benchmark_table"]:
        values = [f"{v:.2f}%" if v is not None else "—"
                  for v in [*row["scores_pct"].values(), row["average_pct"]]]
        setting = row["setting"] + (" †" if row["collapsed"] else "")
        text += "| " + " | ".join([row["model"], setting, str(row["step"]), *values]) + " |\n"
    text += ("\n† Runs collapsed before the planned horizon; the evaluated checkpoint is the "
             "last one saved before collapse.\n\n")

    text += "### Natural-generation throughput and iteration time\n\n"
    text += (f"{natgen['model']} on {natgen['hardware']}, natural EOS up to "
             f"{natgen['max_response_tokens']:,} tokens. {natgen['statistic'].capitalize()}, "
             f"with R3 capture off. Excluded: {', '.join(natgen['excludes'])}. "
             "Parentheses show speedups over Triton BF16 at the same batch size.\n\n")
    triton = {row["batch"]: row for row in natgen["rows"] if row["backend"] == "Triton"}
    flashinfer_bf16 = {
        row["batch"]: row for row in natgen["rows"]
        if row["setting"] == "BF16" and row["backend"] == "FlashInfer TRT-LLM"
    }
    text += ("| Setting | MoE backend | Batch | Iteration (s) ↓ | Rollout (tokens/s) ↑ |\n"
             "|---|---|---:|---:|---:|\n")
    for row in natgen["rows"]:
        baseline = triton[row["batch"]]
        seconds = row["iteration_seconds"]
        tps = row["rollout_tokens_per_second"]
        text += (f"| {row['setting']} | {row['backend']} | {row['batch']} | {seconds:.2f} "
                 f"({baseline['iteration_seconds'] / seconds:.2f}×) | {tps:,} "
                 f"({tps / baseline['rollout_tokens_per_second']:.2f}×) |\n")

    text += ("\n**Shared FlashInfer TRT-LLM backend**\n\n"
             "| Batch | Iteration speedup | Rollout speedup | NVFP4 weight update (s) | Share of iteration |\n"
             "|---:|---:|---:|---:|---:|\n")
    for row in natgen["rows"]:
        if row["setting"] == "NVFP4+TRIAGE":
            baseline = flashinfer_bf16[row["batch"]]
            seconds = row["iteration_seconds"]
            update = row["weight_update_seconds"]
            text += (f"| {row['batch']} | {baseline['iteration_seconds'] / seconds:.2f}× "
                     f"| {row['rollout_tokens_per_second'] / baseline['rollout_tokens_per_second']:.2f}× "
                     f"| {update:.2f} | {update / seconds:.2%} |\n")
    text += (f"\nA separate fixed-workload measurement isolates the TRIAGE learner-update cost: "
             f"**{overhead['percent']}% median overhead (+{overhead['absolute_seconds']} s)** from "
             f"{overhead['pairs']} paired repetitions of one frozen batch on "
             f"{overhead['hardware']}, gating and Repair off versus on. This learner measurement "
             "is separate from the natural-generation iteration timing above.\n")

    math_columns = ("Setting", *MATH_COLUMNS)
    text += "\n### 4B component ablations\n\nScores are percentages.\n\n"
    text += "**From the base checkpoint**\n\n"
    text += score_table(math_columns, data["ablation"]["from_base"], 1)
    text += "\n**Branched from full TRIAGE at step 300**\n\n"
    text += score_table(math_columns, data["ablation"]["from_step_300"], 1)

    text += "\n### Additional downstream benchmarks\n\nScores are percentages.\n\n"
    downstream_columns = ("Model", "Setting", "Step", "LiveCodeBench", "OlympiadBench",
                          "GPQA-Diamond", "MMLU", "Avg.")
    text += score_table(downstream_columns, data["downstream"]["rows"], 3)

    text += "\n### 4B learner–sampler KL and quantized-RL baselines\n\nScores are percentages.\n\n"
    text += score_table(math_columns, [
        *data["learner_sampler_kl"]["rows"], *data["quantized_rl_baselines"]["rows"],
    ], 1)

    text += ("\n### 30B evaluation under common NVFP4 inference\n\n"
             "Scores are percentages. Training hours are estimates based on the original "
             "batch-512 iteration times, excluding initialization, evaluation, and checkpoint saving.\n\n")
    text += score_table((*math_columns, "Est. training (h)"), data["deployment"]["rows"], 1)

    text += ("\n### Original natural-generation timing\n\n"
             "September 2026 timing before the revised weight-update measurements. "
             "The deployment cost estimates above use the batch-512 BF16 and TRIAGE rows.\n\n"
             "| Setting | Batch | Iteration (s) ↓ | Rollout (tokens/s) ↑ |\n|---|---:|---:|---:|\n")
    for row in data["historical_natural_generation"]["rows"]:
        text += (f"| {row['setting']} | {row['batch']} | {row['iteration_seconds']:.1f} "
                 f"| {row['rollout_tokens_per_second']:,} |\n")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = TARGET.read_text()
    for marker in (START, END):
        if marker not in text:
            raise SystemExit(f"{TARGET.relative_to(ROOT)} is missing the {marker!r} marker")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    expected = before + START + "\n\n" + results() + "\n" + END + after
    if text == expected:
        print("Result tables are synchronized")
        return
    if args.check:
        raise SystemExit(f"Stale result tables: {TARGET.relative_to(ROOT)}")
    TARGET.write_text(expected)
    print(f"Updated result tables in {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
