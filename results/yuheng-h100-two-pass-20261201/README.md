# Two-pass rerun of all retrieval experiments on H100

In the original GPU runs, the first generated token never read the FP8 KV cache (see [the top-level README](../../README.md#first-answer-token-and-the-two-pass-runner)). This run repeats every retrieval experiment with [two_pass.py](../../two_pass.py), so that every answer token reads the cache. All prompts are identical to the original runs.

## Setup

| Setting | Value |
| --- | --- |
| GPU | NVIDIA H100 80GB HBM3 (Modal), one GPU per experiment, both cache settings sequentially in one container |
| Software | Python 3.12, vLLM 0.10.1, PyTorch 2.7.1, Transformers 4.57.1, V0 engine, XFormers |
| Model | Qwen/Qwen2.5-0.5B-Instruct, revision 7ae557604adf67be50417f59c2c2f167def9a775, BF16 weights |
| Caches | auto (BF16) and fp8_e4m3 with calculate_kv_scales=True |
| Execution | two_pass.py: prefix caching on, every prompt run twice, only the second run scored. enforce_eager=True, max_num_seqs=1, greedy, 16 output tokens |
| Code | commit 4544255 |
| Uncached tail | 1–15 prompt tokens recomputed at full precision (`recomputed_prompt_tokens`), always question text and chat template |

## Files

| Folder | Experiment | Original run |
| --- | --- | --- |
| [needle](needle) | Single needle, 7 lengths × 3 depths × 20 trials, seed 2026 | [qwen-a100-full](../qwen-a100-full-20261117/README.md), [qwen-a100-long](../qwen-a100-long-20261117/README.md) |
| [early](early) | Needle at 1% and 5% depth, 4,096 to 32,752 tokens | [yuheng-a100-early](../yuheng-a100-early-20261130/README.md) |
| [missing](missing) | Missing-answer control | [yuheng-a100-missing](../yuheng-a100-missing-20261130/README.md) |
| [distractor-sentence](distractor-sentence), [distractor-token](distractor-token) | Distractor main grid, one folder per placement | [logan-5090-distractor-main](../logan-5090-distractor-main-20261129/README.md) |
| [pilot-a100](pilot-a100) | 512-token distractor pilot on A100. The FP8 run fails (see below) | — |
| [pilot-h100](pilot-h100) | The same pilot on H100 | [logan-5090-distractor-pilot](../logan-5090-distractor-pilot-20261129/README.md), sentence d16 |

Each folder holds per-case results (`*-auto.jsonl`, `*-fp8_e4m3.jsonl`), complete logs, `compare.py` output (`*comparison.jsonl`), `two_pass.py check` output (`*first-token-check.txt`), settings.json, nvidia-smi, Python version, pip freeze, and the code commit. Prompt dumps are not included because they are byte-identical to the original runs: the distractor files match the hashes in [logan-5090-distractor-main](../logan-5090-distractor-main-20261129/prompt-files.sha256), and the missing-answer file matches [yuheng-a100-missing](../yuheng-a100-missing-20261130/missing-prompts.jsonl). `prompt-files.sha256` records the hashes. Regenerate the prompts with `--dump-prompts`. The distractor folders also have `accuracy-summary.csv` from distractor_summary.py.

Old runs: A100 one-pass (needle, early, missing) and RTX 5090 one-pass (distractor).

## Correct answers (correct/total)

| Experiment | Old BF16 | Old FP8 | New BF16 | New FP8 | New: answers differ | New: lost | New: gained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single needle | 420/420 | 420/420 | 420/420 | 420/420 | 0 | 0 | 0 |
| Early position | 120/120 | 120/120 | 120/120 | 119/120 | 1 | 1 | 0 |
| Missing answer | 273/280 | 273/280 | 269/280 | 269/280 | 4 | 2 | 2 |
| Distractor, plain | 1,868/2,520 | 1,840/2,520 | 1,874/2,520 | 1,748/2,520 | 544 | 173 | 47 |
| Distractor, NOT FOUND, present | 861/2,520 | 851/2,520 | 872/2,520 | 845/2,520 | 644 | 146 | 119 |
| Distractor, NOT FOUND, absent | 677/840 | 677/840 | 679/840 | 662/840 | 129 | 34 | 17 |

Lost: correct with BF16 only. Gained: correct with FP8 only. Missing answer: all 11 errors in each new condition are false NOT FOUND answers on 512-token prompts that contain the code. Early position: the FP8 error is 389625 instead of 399625 at 4,096 tokens, 5% depth.

## Distractor, plain task, by prompt length (correct/total)

| Tokens | Old BF16 | Old FP8 | New BF16 | New FP8 | New: lost | New: gained |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 349/360 | 348/360 | 348/360 | 346/360 | 3 | 1 |
| 1,024 | 338/360 | 337/360 | 337/360 | 332/360 | 9 | 4 |
| 2,048 | 320/360 | 317/360 | 318/360 | 319/360 | 6 | 7 |
| 4,096 | 300/360 | 294/360 | 302/360 | 277/360 | 37 | 12 |
| 8,192 | 223/360 | 221/360 | 226/360 | 189/360 | 44 | 7 |
| 16,384 | 199/360 | 196/360 | 196/360 | 175/360 | 36 | 15 |
| 32,752 | 139/360 | 127/360 | 147/360 | 110/360 | 38 | 1 |

## Distractor, plain task, by density (correct/total)

| Records per 1k tokens | Old BF16 | Old FP8 | New BF16 | New FP8 | New: lost | New: gained |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 679/840 | 675/840 | 681/840 | 649/840 | 49 | 17 |
| 8 | 637/840 | 633/840 | 641/840 | 601/840 | 53 | 13 |
| 16 | 552/840 | 532/840 | 552/840 | 498/840 | 71 | 17 |

## FP8 answer in the 173 lost plain cases

| FP8 outcome | First digit differs | Same first digit |
| --- | ---: | ---: |
| Distractor code | 92 | 4 |
| Other six-digit code | 40 | 19 |
| Other | 14 | 4 |

## Abstention decision, BF16 vs FP8

| Experiment | Old: flips | New: BF16 abstains, FP8 answers | New: BF16 answers, FP8 abstains |
| --- | ---: | ---: | ---: |
| Missing answer | 0 | 2 | 2 |
| Distractor NOT FOUND, present | 0 | 177 | 146 |
| Distractor NOT FOUND, absent | 0 | 34 | 17 |

## Effective context window, plain task (tokens)

| Configuration | Old BF16 | Old FP8 | New BF16 | New FP8 |
| --- | ---: | ---: | ---: | ---: |
| sentence, d4 | 1,024 | 1,024 | 1,024 | 1,024 |
| sentence, d8 | 2,048 | 2,048 | 2,048 | 2,048 |
| sentence, d16 | 1,024 | 1,024 | 1,024 | 512 |
| token, d4 | 2,048 | 2,048 | 4,096 | 2,048 |
| token, d8 | 2,048 | 2,048 | 4,096 | 512 |
| token, d16 | 1,024 | 1,024 | 1,024 | 1,024 |

Each cell has only 20 trials, so one or two cases can move this metric.

## Check that the FP8 cache is read correctly

\|Δ log-prob\| of the chosen token, BF16 vs FP8, in plain-task cases where the earlier tokens agree:

| Tokens | New, first token | New, second token | Old, second token |
| --- | --- | --- | --- |
| 512–1,024 | med 0.012, p90 0.113 | med 0.0005, p90 0.008 | med 0.0005, p90 0.006 |
| 2,048–4,096 | med 0.029, p90 0.226 | med 0.0004, p90 0.033 | med 0.0004, p90 0.063 |
| 8,192+ | med 0.112, p90 0.416 | med 0.0076, p90 0.283 | med 0.0067, p90 0.281 |

- The first-token log-probability differs between BF16 and FP8 in all 5,880 distractor prompts. In the old runs it never differed.
- From the second token on, the shifts match the old runs, which use the same decode kernel.
- Short prompts are unaffected: plain task at 512 tokens BF16 348/360, FP8 346/360; single needle 420/420 in both; missing-answer absent 140/140 in both.
- The vLLM source carries a TODO that the Triton prefix kernel used on a cache hit had a regression with an FP8 cache. On A100 the FP8 run fails to compile ([pilot-a100](pilot-a100/distractor-fp8_e4m3.log): "type fp8e4nv not supported in this architecture"). On H100 it runs, and the checks above show no sign of misread values. The H100 pilot matches all 15 BF16 and all 15 FP8 answers of the original distractor pilot.

## Effect of changing the setup (BF16 old vs BF16 new)

| Experiment | Same answers/total |
| --- | ---: |
| Single needle | 420/420 |
| Early position | 120/120 |
| Missing answer | 276/280 |
| Distractor | 5,487/5,880 |

Compare BF16 and FP8 within the same run only. The four missing-answer changes are BF16 false abstentions at 512 tokens.

## Commands

Each experiment ran both cache settings through two_pass.py with the original arguments, then compare.py and `two_pass.py check`. For example:

```bash
MODEL_REV=7ae557604adf67be50417f59c2c2f167def9a775
for cache in auto fp8_e4m3; do
  python two_pass.py needle --revision "$MODEL_REV" --cache "$cache" --gpu-dtype bfloat16 \
    --lengths 512 1024 2048 4096 8192 16384 32752 --trials 20 --seed 2026 \
    --output "runs/needle-${cache}.jsonl" > "runs/needle-${cache}.log" 2>&1 || break
done
python compare.py runs/needle-auto.jsonl runs/needle-fp8_e4m3.jsonl
python two_pass.py check runs/needle-auto.jsonl runs/needle-fp8_e4m3.jsonl
```

- Early position: `two_pass.py needle --lengths 4096 16384 32752 --depths 0.01 0.05 --trials 20 --seed 2026 --task needle-early`.
- Missing answer: `two_pass.py missing_answer --lengths 512 1024 2048 4096 8192 16384 32752 --trials 20 --seed 2026`.
- Distractor: the loop in [section 5](../../README.md#5-distractor-retrieval) of the top-level README with the main-grid settings (seed 2026, 20 trials, `--logprobs 5`).
- Pilots: `two_pass.py distractor --lengths 512 --trials 5 --logprobs 5`.

## Summary

- Single needle, early position, missing answer: no measurable FP8 effect.
- Distractor: FP8 loses 126 correct answers on the plain task (−5.0 pp, previously −1.1 pp), growing with length (32,752 tokens: 147/360 vs 110/360). Most losses select a distractor record. The FP8 cache now also flips the NOT FOUND decision.
- The old runs underestimated the FP8 effect because the record choice and the abstention decision are made on the first answer token, which did not read the cache.
