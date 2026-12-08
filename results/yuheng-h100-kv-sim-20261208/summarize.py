"""Summarize the simulated-cache needle run: accuracy by format, length and depth, failure types,
first-token log-prob shifts, and agreement with the earlier two-pass runs on shared prompts.

From this folder (writes main/summary.md):
  python summarize.py main > main/summary.md
"""
import json
from math import comb
from pathlib import Path
import re
import sys

run = Path(sys.argv[1])
old_runs = [Path(p) for p in sys.argv[2:]]
FORMATS = ["auto", "fp8_e4m3", "int8_sim", "int4_sim"]
NAMES = {"auto": "BF16", "fp8_e4m3": "FP8", "int8_sim": "INT8 sim", "int4_sim": "INT4 sim"}
load = lambda p: [json.loads(line) for line in p.read_text().splitlines()]
rows = {f: load(run / f"needle-{f}.jsonl") for f in FORMATS}
base = rows["auto"]
for f in FORMATS:
    assert [r["prompt_sha256"] for r in rows[f]] == [r["prompt_sha256"] for r in base], f
lengths = sorted({r["seq_len"] for r in base})
depths = sorted({r["depth"] for r in base})


def acc(rs):
    return f"{sum(r['correct'] for r in rs)}/{len(rs)}"


print("## Accuracy by length (all depths)")
print("| Format | " + " | ".join(f"{n:,}" for n in lengths) + " | Total |")
for f in FORMATS:
    cells = [acc([r for r in rows[f] if r["seq_len"] == n]) for n in lengths]
    print(f"| {NAMES[f]} | " + " | ".join(cells) + f" | {acc(rows[f])} |")

print("\n## Accuracy by depth (all lengths)")
print("| Format | " + " | ".join(f"{d:.0%}" for d in depths) + " |")
for f in FORMATS:
    print(f"| {NAMES[f]} | " + " | ".join(acc([r for r in rows[f] if r["depth"] == d]) for d in depths) + " |")

for f in ("int4_sim",) + tuple(x for x in FORMATS if x not in ("auto", "int4_sim")):
    if all(r["correct"] for r in rows[f]) and f != "int4_sim":
        continue
    trials = sum(r["seq_len"] == lengths[0] and r["depth"] == depths[0] for r in base)
    print(f"\n## {NAMES[f]}: correct out of {trials}, length x depth")
    print("| Tokens | " + " | ".join(f"{d:.0%}" for d in depths) + " |")
    for n in lengths:
        print(f"| {n:,} | " + " | ".join(
            str(sum(r["correct"] for r in rows[f] if r["seq_len"] == n and r["depth"] == d)) for d in depths) + " |")

print("\n## Paired against BF16")
for f in FORMATS[1:]:
    lost = sum(a["correct"] and not b["correct"] for a, b in zip(base, rows[f]))
    gained = sum(b["correct"] and not a["correct"] for a, b in zip(base, rows[f]))
    differ = sum(a["answer"] != b["answer"] for a, b in zip(base, rows[f]))
    first = sum(a["answer_token_ids"][:1] != b["answer_token_ids"][:1] for a, b in zip(base, rows[f]))
    lp = sum(a["answer_logprobs"][0][0] != b["answer_logprobs"][0][0] for a, b in zip(base, rows[f]))
    k, m = min(lost, gained), lost + gained
    p = min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    shifts = sorted(abs(a["answer_logprobs"][0][0][2] - b["answer_logprobs"][0][0][2])
                    for a, b in zip(base, rows[f]) if a["answer_token_ids"][:1] == b["answer_token_ids"][:1])
    print(f"{NAMES[f]}: lost {lost}, gained {gained}, exact McNemar p={p:.2g}; answers differ {differ}; "
          f"first token differs {first}; first-token log-prob differs {lp}/{len(base)}; "
          f"|dlogprob| median {shifts[len(shifts) // 2]:.4f}, max {shifts[-1]:.4f}")

print("\n## INT4 sim failure types")
types = {}
for r in rows["int4_sim"]:
    if r["correct"]:
        continue
    answer, code = r["answer"].strip(), r["expected"]
    if not answer[:1].isdigit():
        kind = "no digit first (garbled)"
    elif re.fullmatch(r"\d{6}\.?", answer):
        kind = "six digits, wrong"
    elif answer.startswith(code[:2]):
        kind = "right start, then wrong or repeated digits"
    else:
        kind = "other"
    types.setdefault(kind, []).append(r)
for kind, rs in sorted(types.items(), key=lambda item: -len(item[1])):
    by_len = {n: sum(r["seq_len"] == n for r in rs) for n in lengths}
    print(f"{kind}: {len(rs)} {by_len} e.g. {[r['answer'] for r in rs[:3]]} (expected {[r['expected'] for r in rs[:3]]})")
first_ok = sum(r["answer"].strip()[:1] == r["expected"][0] for r in rows["int4_sim"] if not r["correct"])
print(f"wrong answers whose first character is the right first digit: {first_ok}")

print("\n## Effective context (80% rule: every depth >= 80% at this and every shorter length)")
for f in FORMATS:
    best = None
    for n in lengths:
        cells = [[r["correct"] for r in rows[f] if r["seq_len"] == n and r["depth"] == d] for d in depths]
        if all(sum(cell) >= 0.8 * len(cell) for cell in cells):
            best = n
        else:
            break
    print(f"{NAMES[f]}: {best if best else 'below 512'}")

if old_runs:
    print("\n## Agreement with earlier two-pass runs on shared prompts")
    for cache in ("auto", "fp8_e4m3"):
        old = {}
        for directory in old_runs:
            for path in directory.glob(f"*-{cache}.jsonl"):
                for r in load(path):
                    old[r["prompt_sha256"]] = r
        shared = [(old[r["prompt_sha256"]], r) for r in rows[cache] if r["prompt_sha256"] in old]
        same = sum(a["answer"] == b["answer"] for a, b in shared)
        print(f"{NAMES[cache]}: {len(shared)} shared prompts, same answer {same}")
