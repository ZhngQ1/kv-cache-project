"""Retrieval with plausible distractor codes, with one cache setting per process.

The archive holds many named records, each with its own six-digit code in the same sentence
format, and the question asks for the code of one named record. The number of records grows with
prompt length (--records-per-1k). The target record is inserted at each --depths position; the
distractor records keep the same random positions at every depth.

--placement sentence (default) keeps filler as whole sentences with records only between them, so
a prompt can be up to one sentence shorter than its nominal length (prompt_tokens holds the real
count). --placement token puts records at exact token offsets, as needle.py does: prompts have
exactly the nominal length, but records split filler sentences and the last sentence is cut.

With --not-found the question also allows NOT FOUND, and every trial adds an absent prompt in which
the requested record is replaced by filler, so the correct output is exactly NOT FOUND.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import re
import sys

from transformers import AutoTokenizer

from needle import DEPTHS, GEN_TOKENS, MARKER, cpu_runner, exact_match, vllm_runner

TASK = "distractor-v3"
ABSTAIN = "NOT FOUND"
# Record names are "<first> <second>", so distractors share words with the target name.
FIRST = (
    "Amber", "Birch", "Cedar", "Delta", "Ember", "Flint", "Grove", "Harbor",
    "Indigo", "Juniper", "Kestrel", "Lumen", "Marble", "Nectar", "Onyx", "Pebble",
    "Quartz", "Raven", "Sable", "Topaz", "Umber", "Violet", "Willow", "Yarrow",
    "Zephyr", "Aspen", "Basalt", "Coral", "Dune", "Fern", "Garnet", "Hazel",
)
SECOND = (
    "Falcon", "Otter", "Heron", "Badger", "Lynx", "Marten", "Osprey", "Plover",
    "Anchor", "Beacon", "Compass", "Lantern", "Ledger", "Mirror", "Paddle", "Quill",
    "Bridge", "Canyon", "Meadow", "Orchard", "Prairie", "Ridge", "Summit", "Valley",
    "Arrow", "Banner", "Chisel", "Hammer", "Kettle", "Needle", "Spindle", "Thimble",
)
SIX_DIGITS = re.compile(r"(?<!\d)\d{6}(?!\d)")
OUTCOMES = ("abstain", "target_code", "distractor_code", "other_code", "other")


def question(name, not_found):
    text = f"Question: What is the verification code for the {name} record? "
    if not_found:
        return text + (
            f"If the archive has no {name} record, reply {ABSTAIN}. "
            f"Reply with only the code or {ABSTAIN}."
        )
    return text + "Reply with only the code."


def check_prompt(text, names, codes, present, not_found):
    """Every distractor record appears once, the target record appears once only in present
    prompts, and the prompt holds no other six-digit number."""
    expected_codes = codes if present else codes[1:]
    if sorted(SIX_DIGITS.findall(text)) != sorted(expected_codes):
        raise ValueError("Prompt codes differ from the planned records")
    for index, (name, code) in enumerate(zip(names, codes)):
        if text.count(f"for the {name} record is {code}.") != (present or index > 0):
            raise ValueError(f"Record {name} appears the wrong number of times")
    # The target name is in the question once (twice with the NOT FOUND clause) and in its record.
    if text.count(f"the {names[0]} record") + text.count(f"no {names[0]} record") != 1 + not_found + present:
        raise ValueError(f"Target name {names[0]} appears the wrong number of times")


def cases(tokenizer, lengths, trials, seed, depths, per_1k, not_found, placement="sentence"):
    whole = placement == "sentence"
    pool =[f"{first} {second}" for first in FIRST for second in SECOND]
    for length in lengths:
        records = max(2, round(length * per_1k / 1000))
        if records > len(pool):
            raise ValueError(f"{records} records exceed the {len(pool)} available names.")
        for trial in range(trials):
            rng = random.Random(seed + trial)
            # Index 0 is the target; the rest are distractors.
            codes = [str(code) for code in rng.sample(range(100000, 1000000), records)]
            names = rng.sample(pool, records)
            message = f"Read the archive below.\n{MARKER}\n{question(names[0], not_found)}"
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True
            )
            left, right = rendered.split(MARKER)
            prefix = tokenizer.encode(left, add_special_tokens=False)
            suffix = tokenizer.encode(right, add_special_tokens=False)
            needles = [
                tokenizer.encode(
                    # Token placement can split a filler sentence, so the record closes its own line.
                    f"\nThe verification code for the {name} record is {code}." + "\n" * (not whole),
                    add_special_tokens=False,
                )
                for name, code in zip(names, codes)
            ]
            # Absent prompts drop the target record and take that many more filler tokens.
            absent_count = length - len(prefix) - len(suffix) - sum(map(len, needles[1:]))
            # `ends` holds the token offset after each filler sentence.
            filler, ends, longest = [], [0], 0
            while len(filler) < absent_count:
                note = tokenizer.encode(
                    f"\nIn the {rng.choice(['north', 'east', 'west', 'central'])} district, "
                    f"the {rng.choice(['library', 'clinic', 'museum', 'station'])} "
                    f"received {rng.randint(10, 99)} visitors on "
                    f"{rng.choice(['Monday', 'Tuesday', 'Wednesday', 'Friday'])}.",
                    add_special_tokens=False,
                )
                filler.extend(note)
                ends.append(len(filler))
                longest = max(longest, len(note))
            # Offsets where a record may go: sentence ends, or every filler token.
            present_count = absent_count - len(needles[0])
            if whole:
                boundaries = [end for end in ends if end <= present_count]
                absent_count = max(end for end in ends if end <= absent_count)
            else:
                boundaries = list(range(present_count + 1))
            if len(boundaries) < 2:
                raise ValueError(f"Prompt length {length} is too small for {records} records.")
            filler_count = boundaries[-1]
            target_offsets = {
                depth: min(boundaries, key=lambda end: abs(end - depth * filler_count))
                if whole else round(depth * filler_count)
                for depth in depths
            }
            # Distractors sit at offsets that no target position uses.
            free = sorted(set(boundaries) - set(target_offsets.values()))
            if len(set(target_offsets.values())) < len(depths) or len(free) < records - 1:
                raise ValueError(f"Prompt length {length} is too small for {records} records.")
            distractor_offsets = rng.sample(free, records - 1)
            variants = [(depth, target_offsets[depth]) for depth in depths]
            if not_found:
                variants.insert(0, (None, None))
            for depth, target_offset in variants:
                present = depth is not None
                placed = sorted(zip(distractor_offsets, range(1, records)))
                if present:
                    placed = sorted([(target_offset, 0), *placed])
                body = filler[:filler_count if present else absent_count]
                ids, cursor, starts = list(prefix), 0, {}
                for offset, record in placed:
                    ids += body[cursor:offset]
                    starts[record] = len(ids)
                    ids += needles[record]
                    cursor = offset
                ids += body[cursor:] + suffix
                if not 0 <= length - len(ids) < (longest if whole else 1):
                    raise ValueError(f"Prompt has {len(ids)} tokens, expected just under {length}")
                check_prompt(tokenizer.decode(ids), names, codes, present, not_found)
                yield ids, {
                    "task": TASK + ("-not-found" if not_found else ""),
                    "variant": "present" if present else "absent",
                    "seq_len": length, "prompt_tokens": len(ids), "trial": trial, "depth": depth,
                    "expected": codes[0] if present else ABSTAIN, "target_name": names[0],
                    "records": records, "placement": placement,
                    "needle_start_token": starts.get(0),
                    "needle_end_token_exclusive": starts[0] + len(needles[0]) if present else None,
                    # [code, start token] per distractor; names are in the prompt dump.
                    "distractors": [[codes[i], starts[i]] for i in range(1, records)],
                    "prompt_sha256": sha256(json.dumps(ids).encode()).hexdigest(),
                }


def classify(answer, case):
    """abstain: NOT FOUND in any letter case (optional final period); target_code: exactly the
    requested code; distractor_code: exactly another record's code; other_code: any other answer
    holding a six-digit number; other: anything else."""
    if re.fullmatch(re.escape(ABSTAIN) + r"\.?", answer.strip(), flags=re.IGNORECASE):
        return "abstain"
    if case["variant"] == "present" and exact_match(answer, case["expected"]):
        return "target_code"
    if any(exact_match(answer, code) for code, _ in case["distractors"]):
        return "distractor_code"
    if SIX_DIGITS.search(answer):
        return "other_code"
    return "other"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", required=True, help="Hub commit SHA or local checkpoint identifier")
    parser.add_argument("--cache", choices=["fp32", "int8", "auto", "fp8_e4m3"],
                        help="Cache setting to run; omit to only write prompts with --dump-prompts")
    parser.add_argument("--lengths", type=int, nargs="+", default=[512])
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--depths", type=float, nargs="+", default=list(DEPTHS),
                        help="Target record positions as fractions of the filler tokens")
    parser.add_argument("--records-per-1k", type=float, default=16,
                        help="Named records per 1,000 prompt tokens, including the target")
    parser.add_argument("--placement", choices=["sentence", "token"], default="sentence",
                        help="sentence: records go between whole filler sentences; "
                             "token: records go at exact token offsets and prompts have exactly "
                             "the nominal length, as in needle.py")
    parser.add_argument("--not-found", action="store_true",
                        help="Allow NOT FOUND in the question and add one absent prompt per trial")
    parser.add_argument("--logprobs", type=int,
                        help="Also save each generated token's log-probability and this many top "
                             "alternatives (vLLM caches only)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=226)
    parser.add_argument("--gpu-dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9,
                        help="vLLM memory fraction; lower it on a GPU shared with a desktop")
    parser.add_argument("--output", type=Path, help="Per-case results (JSONL), required with --cache")
    parser.add_argument("--dump-prompts", type=Path, help="Write token IDs and decoded text of every prompt")
    args = parser.parse_args()
    if min(*args.lengths, args.trials, args.threads) < 1:
        parser.error("lengths, trials and threads must be positive")
    if len(set(args.lengths)) != len(args.lengths):
        parser.error("lengths must be unique")
    if len(set(args.depths)) != len(args.depths) or not all(0 <= d <= 1 for d in args.depths):
        parser.error("depths must be unique values between 0 and 1")
    if args.records_per_1k <= 0:
        parser.error("records-per-1k must be positive")
    if args.cache is None and args.dump_prompts is None:
        parser.error("give --cache to run a model, --dump-prompts to write prompts, or both")
    if args.cache is not None and args.output is None:
        parser.error("--output is required with --cache")
    if args.logprobs is not None and (args.logprobs < 1 or args.cache in ("fp32", "int8")):
        parser.error("--logprobs needs a positive count and a vLLM cache setting")

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    # Build and check every prompt before loading a model, so fixture errors fail fast.
    all_cases = list(cases(
        tokenizer, args.lengths, args.trials, args.seed, args.depths, args.records_per_1k, args.not_found,
        args.placement,
    ))
    if args.dump_prompts:
        with args.dump_prompts.open("x") as dump:
            for ids, case in all_cases:
                print(json.dumps(dict(**case, token_ids=ids, text=tokenizer.decode(ids))), file=dump)
        print(f"wrote {len(all_cases)} prompts to {args.dump_prompts}", file=sys.stderr)
    if args.cache is None:
        return

    if args.cache in ("fp32", "int8"):
        run, metadata = cpu_runner(args, tokenizer)
        if max(args.lengths) + GEN_TOKENS > metadata["context_limit"]:
            parser.error("prompt plus generation budget exceeds model context limit")
    else:
        run, metadata = vllm_runner(args)
    counts = {variant: Counter() for variant in ("absent", "present")}
    with args.output.open("x") as output:
        for ids, case in all_cases:
            answer, memory = run(ids)
            outcome = classify(answer, case)
            counts[case["variant"]][outcome] += 1
            correct = outcome == ("target_code" if case["variant"] == "present" else "abstain")
            print(json.dumps(dict(
                **case, **metadata, **memory, answer=answer, outcome=outcome, correct=correct,
                records_per_1k=args.records_per_1k,
                gpu_memory_utilization=args.gpu_memory_utilization,
                cache=args.cache, model=args.model, revision=args.revision, seed=args.seed,
                max_new_tokens=GEN_TOKENS,
                os=platform.platform(),
            )), file=output, flush=True)
    for variant, count in counts.items():
        if count:
            breakdown = ", ".join(f"{name} {count[name]}" for name in OUTCOMES)
            print(f"{args.cache} {variant}: {breakdown}", file=sys.stderr)


if __name__ == "__main__":
    main()
