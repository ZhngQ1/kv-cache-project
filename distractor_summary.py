"""Summarize paired distractor runs in a results folder, and optionally plot accuracy by length.

Reads every <name>-auto.jsonl with its <name>-fp8_e4m3.jsonl, writes accuracy-summary.csv with one
row per placement, task, density, length, and depth, and with --plots writes accuracy-*.png/svg.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from compare import load

# Same classes as distractor.py, repeated here so the plotting environment needs no model libraries.
OUTCOMES = ("abstain", "target_code", "distractor_code", "other_code", "other")
CACHES = {"auto": "bf16", "fp8_e4m3": "fp8"}


def later_token_shifts(before, after):
    """Absolute BF16/FP8 log-probability differences for the BF16 token at every answer position
    after the first that both runs reached with the same preceding tokens."""
    ids, other = before["answer_token_ids"], after["answer_token_ids"]
    for step in range(1, min(len(ids), len(other))):
        if ids[:step] != other[:step]:
            break
        quantized = {token: logprob for token, _, logprob in after["answer_logprobs"][step]}
        if ids[step] in quantized:
            native = {token: logprob for token, _, logprob in before["answer_logprobs"][step]}
            yield abs(native[ids[step]] - quantized[ids[step]])


def summarize(root):
    for baseline_path in sorted(root.glob("*-auto.jsonl")):
        quantized_path = baseline_path.with_name(baseline_path.name.replace("-auto.", "-fp8_e4m3."))
        baseline = load(baseline_path)
        # Skip other tasks' runs that share the folder.
        if not str(next(iter(baseline.values())).get("task", "")).startswith("distractor"):
            continue
        quantized = load(quantized_path)
        if baseline.keys() != quantized.keys():
            raise ValueError(f"{baseline_path.name} and {quantized_path.name} hold different cases.")
        groups = defaultdict(list)
        for key, before in baseline.items():
            after = quantized[key]
            if before["prompt_sha256"] != after["prompt_sha256"]:
                raise ValueError(f"Case {key} in {baseline_path.name} has different prompts.")
            groups[key[:2]].append((before, after))
        order = lambda item: (item[0][0], item[0][1] is not None, item[0][1] or 0)
        for (length, depth), pairs in sorted(groups.items(), key=order):
            first = pairs[0][0]
            row = dict(
                placement=first["placement"],
                task="not-found" if first["task"].endswith("not-found") else "plain",
                records_per_1k=first["records_per_1k"], seq_len=length, records=first["records"],
                variant=first["variant"], depth=depth, trials=len(pairs),
                bf16_correct=sum(before["correct"] for before, _ in pairs),
                fp8_correct=sum(after["correct"] for _, after in pairs),
                lost=sum(before["correct"] and not after["correct"] for before, after in pairs),
                gained=sum(after["correct"] and not before["correct"] for before, after in pairs),
                answers_differ=sum(before["answer"] != after["answer"] for before, after in pairs),
            )
            for index, label in enumerate(CACHES.values()):
                counts = Counter(pair[index]["outcome"] for pair in pairs)
                row.update({f"{label}_{outcome}": counts[outcome] for outcome in OUTCOMES})
            if "answer_logprobs" in first:
                # The first answer token is computed before the prompt's cache is read back, so it
                # should not depend on the cache dtype; later tokens read the stored cache.
                shifts = [shift for before, after in pairs for shift in later_token_shifts(before, after)]
                row.update(
                    first_token_identical=sum(
                        before["answer_logprobs"][0] == after["answer_logprobs"][0] for before, after in pairs
                    ),
                    later_tokens_compared=len(shifts),
                    later_logprob_abs_diff_mean=round(mean(shifts), 5) if shifts else "",
                    later_logprob_abs_diff_max=round(max(shifts), 5) if shifts else "",
                )
            yield row


def plot(root, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"bf16": "#2a78d6", "fp8": "#eb6834"}
    styles = {"bf16": dict(marker="o", linestyle="-"), "fp8": dict(marker="s", linestyle="--")}
    labels = {"bf16": "BF16 cache", "fp8": "FP8 cache"}
    figures = {
        "plain": ("plain", "present", "Correct code"),
        "notfound-present": ("not-found", "present", "Correct code, record present"),
        "notfound-absent": ("not-found", "absent", "NOT FOUND, record absent"),
    }
    placements = sorted({row["placement"] for row in rows})
    densities = sorted({row["records_per_1k"] for row in rows})
    for name, (task, variant, ylabel) in figures.items():
        chosen = [row for row in rows if row["task"] == task and row["variant"] == variant]
        lengths = sorted({row["seq_len"] for row in chosen})
        if len(lengths) < 2:
            continue
        fig, axes = plt.subplots(
            len(placements), len(densities), figsize=(3.6 * len(densities), 2.7 * len(placements)),
            sharex=True, sharey=True, squeeze=False, facecolor="#fcfcfb",
        )
        for i, placement in enumerate(placements):
            for j, density in enumerate(densities):
                ax = axes[i][j]
                ax.set_facecolor("#fcfcfb")
                for cache in CACHES.values():
                    rates = []
                    for length in lengths:
                        cell = [row for row in chosen if (row["placement"], row["records_per_1k"], row["seq_len"])
                                == (placement, density, length)]
                        rates.append(100 * sum(row[f"{cache}_correct"] for row in cell)
                                     / sum(row["trials"] for row in cell))
                    ax.plot(range(len(lengths)), rates, color=colors[cache], linewidth=2, markersize=5,
                            markeredgecolor="#fcfcfb", label=labels[cache], **styles[cache])
                ax.set_title(f"{placement} placement, {density:g} records per 1,000 tokens",
                             fontsize=9, color="#0b0b0b")
                ax.set_ylim(-4, 104)
                ax.set_xticks(range(len(lengths)), [f"{length:,}" for length in lengths], rotation=45, ha="right")
                ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
                ax.tick_params(colors="#52514e", labelsize=8, length=0)
                for side in ax.spines.values():
                    side.set_visible(False)
                if j == 0:
                    ax.set_ylabel(f"{ylabel} (%)", fontsize=9, color="#52514e")
                if i == len(placements) - 1:
                    ax.set_xlabel("Prompt tokens", fontsize=9, color="#52514e")
        axes[0][-1].legend(frameon=False, fontsize=8, loc="lower left")
        fig.tight_layout()
        for suffix in ("png", "svg"):
            fig.savefig(root / f"accuracy-{name}.{suffix}", dpi=200, facecolor=fig.get_facecolor())
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--plots", action="store_true", help="Also write accuracy figures (needs matplotlib)")
    args = parser.parse_args()
    rows = list(summarize(args.results_dir))
    with (args.results_dir / "accuracy-summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.plots:
        plot(args.results_dir, rows)
    print(f"summarized {sum(row['trials'] for row in rows)} paired cases in {len(rows)} cells")
