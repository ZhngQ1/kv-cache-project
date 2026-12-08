# Simulated INT8 and INT4 KV caches on the single-needle task (H100)

vLLM 0.10.1 stores the KV cache only in the model dtype or in FP8. To measure how lower cache precision affects retrieval, [kv_sim.py](../../kv_sim.py) simulates INT8 and INT4 caches inside the same engine. The main run compares four cache formats on the same 400 single-needle prompts: native BF16, FP8, simulated INT8, and simulated INT4. All four run through the two-pass procedure of [two_pass.py](../../two_pass.py), so every answer token, including the first, reads the cache.

BF16, FP8, and simulated INT8 all retrieve the code on nearly every prompt. FP8 loses one prompt and INT8 loses none. Simulated INT4 retrieves 95 of 400, and accuracy falls with prompt length, from 64% at 512 tokens to 3% at 32,752 tokens.

## Simulation method

Before vLLM writes a layer's new keys and values to the paged cache, kv_sim.py quantizes a copy and writes the copy. The layer's current attention step still uses the unquantized tensors, as with the FP8 cache. Later reads from the cache return the quantized values.

| Setting | Value |
| --- | --- |
| Rounding | Asymmetric round-to-nearest to 2^bits levels between each group's minimum and maximum |
| Groups | 32 consecutive channels of the head dimension, separately for every token and KV head (head dimension 64, so two groups per head) |
| Scale and minimum | Rounded to FP16, as a real cache would store them |
| Keys | Quantized after RoPE, as vLLM writes them |
| Storage | Values are dequantized and stored in the BF16 cache. Cache memory is unchanged |

The patch replaces `PagedAttention.write_to_paged_cache`, which only the V0 engine with the XFormers backend uses. Every record stores `kv_sim_rows_written`, the number of key rows that went through the quantizer, summed over layers and both passes. It is about 24 times the prompt length for every prompt, one row per token in each of the model's 24 layers, so the quantizer covered every layer. kv_sim.py stops with an error if a prompt's count is below its length.

The simulation measures accuracy only. It does not reduce memory and does not measure latency. The footprint of a real INT8 or INT4 cache is calculated below.

## Setup

| Setting | Value |
| --- | --- |
| GPU | NVIDIA H100 80GB HBM3 (Modal). Four formats sequentially in one container for the main run |
| Software | Python 3.12.16, vLLM 0.10.1, PyTorch 2.7.1, Transformers 4.57.1, V0 engine, XFormers |
| Model | Qwen/Qwen2.5-0.5B-Instruct, revision 7ae557604adf67be50417f59c2c2f167def9a775, BF16 weights |
| Formats | `auto` (BF16), `fp8_e4m3` with calculate_kv_scales=True, `int8_sim` and `int4_sim` (kv_sim.py on the BF16 cache, group size 32) |
| Execution | two_pass.py: prefix caching on, every prompt run twice, only the second run scored. enforce_eager=True, max_num_seqs=1, greedy, 16 output tokens, gpu_memory_utilization 0.9 |
| Task | Single needle from needle.py, unchanged prompt text and scoring (exact six-digit code, optional final period) |
| Main grid | 512, 4,096, 16,384, 32,752 tokens × depths 1%, 5%, 10%, 50%, 90% × 20 trials, seed 2026. 400 prompts per format |
| Pilot grid | 512 and 32,752 tokens × the same five depths × 5 trials, seed 226. 50 prompts per format |
| Log-probabilities | `--logprobs 5`: each answer token's log-probability and the top five alternatives |
| Code | commit 701c19b |

All prompt lengths are multiples of the 16-token block size, and the scored run reports every prompt token as cached (`recomputed_prompt_tokens` is 0 in all records).

Commands, from the repository root, for each run folder (`--trials`, `--lengths` and `--seed` as in the grids above):

```bash
COMMON="--revision 7ae557604adf67be50417f59c2c2f167def9a775 --gpu-dtype bfloat16 \
  --lengths 512 4096 16384 32752 --depths 0.01 0.05 0.1 0.5 0.9 --trials 20 --seed 2026 \
  --logprobs 5 --task needle-sim"
python two_pass.py needle $COMMON --cache auto --output needle-auto.jsonl
python two_pass.py needle $COMMON --cache fp8_e4m3 --output needle-fp8_e4m3.jsonl
python kv_sim.py --bits 8 --group-size 32 needle $COMMON --output needle-int8_sim.jsonl
python kv_sim.py --bits 4 --group-size 32 needle $COMMON --output needle-int4_sim.jsonl
python compare.py needle-auto.jsonl needle-int4_sim.jsonl
python two_pass.py check needle-auto.jsonl needle-int4_sim.jsonl
```

The pilot runs use `--task needle-int4-pilot-sim`.

## Files

| Folder | Run | Formats |
| --- | --- | --- |
| [pilot-int4](pilot-int4) | Pilot | BF16, FP8, INT4 sim |
| [pilot-int8](pilot-int8) | Pilot, INT8 control on the same prompts, run after the INT4 pilot | BF16, INT8 sim |
| [main](main) | Main grid | BF16, FP8, INT8 sim, INT4 sim |

Each folder holds per-case results (`needle-<format>.jsonl`), complete logs, compare.py output against BF16 (`comparison.jsonl` for FP8, `comparison-<format>.jsonl` for the simulated formats), `two_pass.py check` output (`first-token-check*.txt`), settings.json, nvidia-smi, Python version, pip freeze, and the code commit. [summarize.py](summarize.py) produces [main/summary.md](main/summary.md), the source of the tables below.

## Pilot

| Format | 512 tokens | 32,752 tokens | Total |
| --- | ---: | ---: | ---: |
| BF16 | 25/25 | 25/25 | 50/50 |
| FP8 | 25/25 | 25/25 | 50/50 |
| INT8 sim | 25/25 | 25/25 | 50/50 |
| INT4 sim | 18/25 | 4/25 | 22/50 |

The pilot checked that the simulation reaches the cache reads before the main run. Against BF16, the first answer token's log-probability differs on 50 of 50 prompts for FP8, INT8 sim, and INT4 sim. INT8 sim gives the same answer as BF16 on all 50 prompts, which shows that the simulation itself does not damage retrieval. The BF16 runs of the two pilot folders are identical on all 50 prompts, including every log-probability.

## Main results

Correct answers by prompt length, over all five depths:

| Format | 512 | 4,096 | 16,384 | 32,752 | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 100/100 | 100/100 | 100/100 | 100/100 | 400/400 |
| FP8 | 100/100 | 100/100 | 100/100 | 99/100 | 399/400 |
| INT8 sim | 100/100 | 100/100 | 100/100 | 100/100 | 400/400 |
| INT4 sim | 64/100 | 15/100 | 13/100 | 3/100 | 95/400 |

Correct answers by depth, over all four lengths:

| Format | 1% | 5% | 10% | 50% | 90% |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 80/80 | 80/80 | 80/80 | 80/80 | 80/80 |
| FP8 | 80/80 | 79/80 | 80/80 | 80/80 | 80/80 |
| INT8 sim | 80/80 | 80/80 | 80/80 | 80/80 | 80/80 |
| INT4 sim | 19/80 | 15/80 | 18/80 | 21/80 | 22/80 |

INT4 sim, correct out of 20 per cell:

| Tokens | 1% | 5% | 10% | 50% | 90% |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 12 | 9 | 14 | 14 | 15 |
| 4,096 | 3 | 4 | 1 | 4 | 3 |
| 16,384 | 3 | 2 | 3 | 3 | 2 |
| 32,752 | 1 | 0 | 0 | 0 | 2 |

The FP8 error is `2293333` instead of 229333 at 32,752 tokens, 5% depth, trial 18.

### Paired comparison against BF16

| Format | Lost | Gained | Answers differ | First token differs | First-token log-prob differs | Median \|Δ log-prob\|, first token | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 | 1 | 0 | 1 | 0 | 400 | 0.0057 | 0.2354 |
| INT8 sim | 0 | 0 | 0 | 0 | 400 | 0.0019 | 0.0530 |
| INT4 sim | 305 | 0 | 305 | 54 | 400 | 0.0447 | 0.6791 |

Lost: correct with BF16 only. Gained: correct with the other format only. The log-probability shift is for the first answer token, on prompts where both formats chose the same first token (346 for INT4 sim, all 400 for the others). For INT4 sim, an exact McNemar test on the 305 discordant pairs gives p ≈ 3 × 10⁻⁹².

### INT4 sim failures

| Answer | 512 | 4,096 | 16,384 | 32,752 | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starts with the code's first two digits, then wrong, missing or repeated digits | 33 | 77 | 72 | 38 | 220 |
| First character is not a digit | 0 | 0 | 13 | 37 | 50 |
| Starts with a digit, other | 0 | 7 | 0 | 14 | 21 |
| Six digits, wrong | 3 | 1 | 2 | 8 | 14 |

Of the 305 wrong answers, 253 begin with the correct first digit. Typical answers are `2222222222222222` for 224906 and `6544444444` for 654493. The 50 answers that do not start with a digit all occur at 16,384 and 32,752 tokens, and 41 of them begin with `ascus`.

## Effective context

Under the project's definition (at least 80% exact match at every tested depth, at this and every shorter tested length), BF16, FP8, and INT8 sim support at least 32,752 tokens on this task, the longest tested length. INT4 sim does not reach 80% at every depth even at 512 tokens.

## Cache footprint

| Format | Bytes per 32 cached values | Relative to BF16 | Logged GPU cache blocks (69.04 GiB pool) |
| --- | ---: | ---: | ---: |
| BF16 | 64 | 100% | 377,067 |
| FP8 | 32 | 50% | 754,134 |
| INT8, real | 32 + 4 (FP16 scale and minimum) = 36 | 56.25% | not measured |
| INT4, real | 16 + 4 = 20 | 31.25% | not measured |

FP8 uses one scale per layer for keys and one for values, so its scale storage is negligible. The INT8 and INT4 rows are calculated for a cache that stores the codes with one FP16 scale and minimum per group of 32. The simulated runs allocate the BF16 block count.

## Interpretation and limits

- Down to eight bits, cache precision does not affect this task. INT8 sim matches BF16 on every answer, and FP8 changes one answer in 400. Both stay at the ceiling for a single salient needle.
- Simulated INT4 is the first setting on this task where retrieval fails. The failures depend mainly on prompt length, not on needle depth: summed over lengths, every depth scores 15 to 22 of 80. At 512 tokens, the three depths up to 10% score 35/60 (58%) and the 50% and 90% depths 29/40 (72%), a weak difference at 20 trials per cell. At 4,096 tokens and longer, every cell scores 0 to 4 of 20 and no depth pattern remains.
- Most INT4 failures begin with the correct first digit and then corrupt the rest of the code, so the model usually finds the needle but cannot copy all six digits from the quantized cache. Answers that do not begin with a digit appear only at 16,384 tokens and longer. One reading is that quantization noise in every cached key adds noise to every attention score, and more tokens compete with the needle as the prompt grows. The experiment does not test this explanation.
- The result applies to this quantization scheme only: per-token groups of 32, round-to-nearest, keys after RoPE. Other schemes, such as per-channel keys, outlier handling, or smaller groups, were not tested.
- FP8 and the simulated formats differ in scale granularity as well as bit width: FP8 uses one scale per layer for keys and one for values, the simulated formats one scale and minimum per group of 32.
- The simulation stores dequantized values in BF16. A real INT4 kernel would dequantize inside attention, so arithmetic order may differ slightly, but attention reads the same values.
- The 20 trials reuse the same codes and archive text across lengths and depths, so the 400 prompts are not independent draws. Lengths between 512 and 4,096 tokens were not tested, so the grid does not show where INT4 sim falls from 64% to 15%. Lengths below 512 were not tested either.
