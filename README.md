# KV Cache Optimization: Memory Savings and Retrieval Reliability

UCSD ECE 226 final project, Group 9: Charles Zhang, Yuheng Li, Logan Bledsoe.

The KV cache grows linearly with the prompt, and on memory-limited devices it can exceed the model weights. This project measures two ways to shrink it and checks what they cost in retrieval from long prompts:

- **Fewer KV heads (GQA).** In a controlled comparison, GQA with 2 KV heads stores 75% less KV payload than MHA with 8 KV heads at every length.
- **Lower cache precision.** On Qwen2.5-0.5B-Instruct with prompts up to 32,752 tokens, an FP8 cache halves the cache and leaves single-needle retrieval at the ceiling, including needles in the first 1% of the prompt. With many similar distractor records, FP8 lowers accuracy by 5.0 percentage points, and the gap grows with prompt length. A simulated INT8 cache matches BF16, while a simulated per-token INT4 cache retrieves 95 of 400 codes.

## Results at a glance

Correct answers per cache format. All retrieval runs use the two-pass procedure described [below](#first-answer-token-and-the-two-pass-procedure), so every answer token reads the cache.

| Experiment | Prompts per format | BF16 | FP8 | INT8 (sim) | INT4 (sim) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Single needle](#2-single-needle-retrieval) | 420 | 420 | 420 | — | — |
| [Early position](#3-early-position-retrieval), needle at 1% or 5% | 120 | 120 | 119 | — | — |
| [Missing answer](#4-missing-answer-control), code absent: NOT FOUND | 140 | 140 | 140 | — | — |
| [Missing answer](#4-missing-answer-control), code present: code | 140 | 129 | 129 | — | — |
| [Distractor](#5-distractor-retrieval), plain task | 2,520 | 1,874 | 1,748 | — | — |
| [Distractor](#5-distractor-retrieval), NOT FOUND task, record present: code | 2,520 | 872 | 845 | — | — |
| [Distractor](#5-distractor-retrieval), NOT FOUND task, record absent: NOT FOUND | 840 | 679 | 662 | — | — |
| [Simulated low-bit caches](#6-simulated-int8-and-int4-caches) | 400 | 400 | 399 | 400 | 95 |

| KV cache measurement | Result |
| --- | --- |
| [MHA vs. GQA](#1-mha-vs-gqa), KV payload | 75% smaller with GQA at every length; peak GPU allocation 28.6% lower at 8,192 tokens |
| FP8 cache capacity (H100, 69.04 GiB pool) | 754,134 cache blocks vs. 377,067 with BF16 |
| INT8 / INT4 cache footprint (calculated) | 56% / 31% of BF16, with an FP16 scale and minimum per 32 values |

## Repository layout

| File | Purpose |
| --- | --- |
| [baseline.py](baseline.py) | MHA/GQA benchmark: KV payload, peak memory, and prefill time |
| [plot_baseline.py](plot_baseline.py) | Figures for the MHA/GQA benchmark |
| [needle.py](needle.py) | Single-needle retrieval at configurable lengths and depths |
| [missing_answer.py](missing_answer.py) | Missing-answer control with paired absent and present prompts |
| [distractor.py](distractor.py) | Retrieval among named distractor records, with an optional NOT FOUND variant |
| [distractor_summary.py](distractor_summary.py) | Accuracy summary and figures for distractor runs |
| [two_pass.py](two_pass.py) | Runs any retrieval script so the first answer token reads the cache; `check` verifies a finished pair |
| [kv_sim.py](kv_sim.py) | Simulated INT8/INT4 cache on top of two_pass.py |
| [compare.py](compare.py) | Checks that two runs used identical prompts and summarizes paired accuracy by length and depth |
| [int8_cache.py](int8_cache.py) | CPU INT8 cache with FP32 scales, used by the CPU path of the retrieval scripts |
| [smoke_test.py](smoke_test.py) | Offline checks of all CPU code paths with a random local Qwen2 fixture |
| [results/](results) | One folder per run: per-case records, logs, settings, environment, and a README |

The retrieval scripts take `--cache fp32` or `int8` for a CPU run with Transformers, and `--cache auto` or `fp8_e4m3` for a GPU run with vLLM. Every record stores the prompt's SHA-256, so compare.py can verify that two runs saw identical token IDs.

## Setup

### Environments

The CPU benchmark and the offline tests use [requirements.txt](requirements.txt) (PyTorch 2.9.1, Transformers 4.57.1, Python 3.12 or 3.13):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
```

GPU retrieval uses a separate Linux environment with [requirements-vllm.txt](requirements-vllm.txt) (vLLM 0.10.1, which installs PyTorch 2.7.1). Figures need [requirements-plots.txt](requirements-plots.txt).

### Retrieval configuration

| Setting | Value |
| --- | --- |
| Model | Qwen/Qwen2.5-0.5B-Instruct, Hub commit `7ae5576` for weights and tokenizer (`MODEL_REV` below) |
| GPU | NVIDIA H100 80GB HBM3 on Modal. Within an experiment, all cache formats ran sequentially in one container |
| Software | Python 3.12, vLLM 0.10.1, PyTorch 2.7.1+cu126, Transformers 4.57.1 |
| Engine | V0 (`VLLM_USE_V1=0`), XFormers backend (`VLLM_ATTENTION_BACKEND=XFORMERS`). The scripts set both unless the environment defines them |
| Weights | BF16 in every condition |
| Caches | `auto` (BF16, the model dtype) and `fp8_e4m3` with `calculate_kv_scales=True` |
| Execution | two_pass.py with prefix caching, `enforce_eager=True`, `max_num_seqs=1`, `gpu_memory_utilization=0.9` |
| Generation | Greedy, temperature 0, at most 16 output tokens |
| Context | Longest prompt 32,752 tokens, plus 16 output tokens = 32,768 |

Within a comparison, prompts, seeds, request order, and generation settings are identical, so the cache format is the only difference. Each results folder stores settings.json, nvidia-smi, the Python version, pip freeze, the code commit, complete logs, and per-case records.

The retrieval scripts require `--revision`. All commands below pin the model to the commit used in every run:

```bash
MODEL_REV=7ae557604adf67be50417f59c2c2f167def9a775
```

### First answer token and the two-pass procedure

With prefix caching disabled, vLLM's prompt pass attends over the full-precision keys and values and only writes the quantized copy to the cache. The first generated token is sampled from that pass, so it never reads the quantized cache; only later tokens do. In these tasks, the first token is the first digit of the code, or the start of NOT FOUND, so it decides which record the model picks and whether it abstains.

[two_pass.py](two_pass.py) enables prefix caching and runs every prompt twice:

1. Clear the prefix cache.
2. Generate one token. This computes the prompt at full precision and leaves its cache blocks in the prefix cache.
3. Generate the answer from the same prompt. This run hits those blocks, so attention reads the earlier tokens from the cache, and the first answer token depends on the cache format.

Only the third step is scored, and every cache format goes through the same wrapper. Only full 16-token blocks are cached, so the last 0–15 prompt tokens, which are always the end of the question and the chat template, are recomputed at full precision. `python two_pass.py check A.jsonl B.jsonl` reports how often the first token, its log-probability (with `--logprobs`), and the full answer differ between two runs. In every run that saved log-probabilities (the distractor grid and the simulated-cache runs), the first-token log-probability differs between BF16 and FP8 on every prompt.

Earlier one-pass runs, in which the first answer token did not read the cache, are kept in `results/` for reference and are not reported here. The two-pass FP8 run does not work on A100: Triton cannot compile the prefix kernel for fp8e4nv on that architecture.

## 1. MHA vs. GQA

The benchmark compares two randomly initialized Llama models that differ only in the number of KV heads: 4 layers, hidden size 256, 8 query heads, head dimension 32, batch size 1. MHA has 8 KV heads and GQA has 2. Both see identical input IDs. The script sums the actual K/V tensor bytes and checks them against `2 × batch × layers × tokens × KV heads × head dimension × bytes per element` on every run. GB is decimal.

```bash
python baseline.py --lengths 128 512 1024 2048 4096 8192 > runs/mha-gqa-cpu.jsonl
python baseline.py --device cuda --dtype float16 --repeats 20 \
  --lengths 128 512 1024 2048 4096 8192 > runs/mha-gqa-cuda.jsonl
```

| Measurement at 8,192 tokens | MHA | GQA |
| --- | ---: | ---: |
| KV payload, CPU FP32 (GB) | 0.067109 | 0.016777 |
| KV payload, A100 FP16 (GB) | 0.033554 | 0.008389 |
| Peak CUDA allocation, A100 FP16 (GB) | 0.090707 | 0.064755 |
| Prefill time, A100 FP16, mean of 20 (ms) | 5.341 ± 0.023 | 4.948 ± 0.023 |

![KV payload by prompt length](results/charles-a100-fp16-20repeats/kv-cache-growth.png)

KV payload grows linearly, at 4,096 bytes per token for MHA and 1,024 for GQA in FP16, so GQA stores 75% less at every length. Peak allocation includes weights and temporary tensors, so it falls by less (28.6% at 8,192 tokens). Prefill times stay near 5 ms for both models and differ by less than 2% up to 4,096 tokens; the 7.4% difference at 8,192 tokens comes from one session with MHA run before GQA and is not a general speedup claim. Results: [CPU](results/charles-cpu-2026-11-17/README.md), [A100](results/charles-a100-fp16-20repeats/README.md).

## 2. Single-needle retrieval

A synthetic archive of filler sentences ("In the north district, the library received 42 visitors on Monday.") hides one sentence with a random six-digit code ("The archive's verification code is 382915."). The question asks for the code only. An answer is correct if it is exactly the code, with an optional final period. Length counts the chat template and question. Depth is the needle's position as a fraction of the filler tokens.

The grid has 7 lengths (512 to 32,752 tokens) × 3 depths (10%, 50%, 90%) × 20 trials, seed 2026.

```bash
for cache in auto fp8_e4m3; do
  python two_pass.py needle --revision "$MODEL_REV" --cache "$cache" --gpu-dtype bfloat16 \
    --lengths 512 1024 2048 4096 8192 16384 32752 --trials 20 --seed 2026 \
    --output "runs/needle-${cache}.jsonl" > "runs/needle-${cache}.log" 2>&1 || break
done
python compare.py runs/needle-auto.jsonl runs/needle-fp8_e4m3.jsonl
python two_pass.py check runs/needle-auto.jsonl runs/needle-fp8_e4m3.jsonl
```

BF16 and FP8 both score 420/420 and give identical answers on every prompt. As a working definition, the effective context window is the longest tested length at which every depth reaches at least 80% exact match, at that length and every shorter one. Both caches reach at least 32,752 tokens, the longest tested length. [Results](results/yuheng-h100-two-pass-20261201/needle)

## 3. Early-position retrieval

This experiment tests whether the model forgets the start of a long prompt. It repeats the single-needle task with the needle at 1% and 5% depth, at 4,096, 16,384, and 32,752 tokens, with 20 trials and seed 2026. The trials share codes and archive text with the single-needle grid, so only the needle position differs. At 32,752 tokens and 1% depth, the needle starts at token 356 and is followed by more than 32,000 tokens.

```bash
for cache in auto fp8_e4m3; do
  python two_pass.py needle --revision "$MODEL_REV" --cache "$cache" --gpu-dtype bfloat16 \
    --lengths 4096 16384 32752 --depths 0.01 0.05 --trials 20 --seed 2026 --task needle-early \
    --output "runs/early-${cache}.jsonl" > "runs/early-${cache}.log" 2>&1 || break
done
```

BF16 scores 120/120 and FP8 119/120. The FP8 error is one wrong digit (389625 instead of 399625) at 4,096 tokens and 5% depth. Neither cache forgets an early needle on this task. [Results](results/yuheng-h100-two-pass-20261201/early)

## 4. Missing-answer control

A perfect score could also come from a model that always outputs a six-digit number. This control asks whether the model abstains when there is no code. Each trial gives two prompts of equal length with the same archive. The absent prompt has no code, and the correct answer is NOT FOUND. The present prompt has the code at 50% depth. The question allows abstention:

> What is the archive's verification code? If the archive does not contain a verification code, reply NOT FOUND. Reply with only the code or NOT FOUND.

Answers are classified as abstain (NOT FOUND in any case, optional period), target code, other six-digit code, or other. The grid has 7 lengths (512 to 32,752) × 20 trials, seed 2026.

```bash
for cache in auto fp8_e4m3; do
  python two_pass.py missing_answer --revision "$MODEL_REV" --cache "$cache" --gpu-dtype bfloat16 \
    --lengths 512 1024 2048 4096 8192 16384 32752 --trials 20 --seed 2026 \
    --output "runs/missing-${cache}.jsonl" > "runs/missing-${cache}.log" 2>&1 || break
done
```

| Prompt tokens | Absent prompts | Present prompts |
| ---: | --- | --- |
| 512 | NOT FOUND 20/20 | code 9/20, NOT FOUND 11/20 |
| 1,024 to 32,752 | NOT FOUND 20/20 at each length | code 20/20 at each length |

The table holds for both caches. The model never invents a code. At 512 tokens it also answers NOT FOUND on 11 of 20 prompts that contain the code, so its perfect abstention at that length partly reflects a bias toward NOT FOUND. FP8 changes 4 of 280 answers, all on 512-token present prompts, two in each direction. [Results](results/yuheng-h100-two-pass-20261201/missing)

## 5. Distractor retrieval

The single needle is easy to find, so this task adds competition. The archive holds many named records in the same format, each with its own code, and the question asks for one of them:

> The verification code for the Grove Meadow record is 224906.
>
> Question: What is the verification code for the Grove Meadow record? Reply with only the code.

Names are two words from fixed lists (1,024 combinations), so distractors can share a word with the target. Exactly one record matches the requested name, and its code appears nowhere else. The number of records is `round(length × density / 1000)`. Answers are classified as target code, distractor code, other code, abstain, or other.

The grid crosses:

- 7 lengths (512 to 32,752) × 3 depths (10%, 50%, 90%) × 20 trials, seed 2026
- densities of 4, 8, and 16 records per 1,000 tokens
- two placements: `sentence` puts records between whole filler sentences, `token` at exact token offsets
- the plain task and a NOT FOUND task (`--not-found`), which allows abstention and adds one prompt per trial without the target record

```bash
for placement in sentence token; do
  for task in "" "--not-found"; do
    for density in 4 8 16; do
      name="${placement}${task:+-notfound}-d${density}"
      for cache in auto fp8_e4m3; do
        python two_pass.py distractor --revision "$MODEL_REV" --cache "$cache" --gpu-dtype bfloat16 \
          --lengths 512 1024 2048 4096 8192 16384 32752 --trials 20 --seed 2026 \
          --placement "$placement" $task --records-per-1k "$density" --logprobs 5 \
          --output "runs/${name}-${cache}.jsonl" > "runs/${name}-${cache}.log" 2>&1 || break
      done
    done
  done
done
python distractor_summary.py runs --plots
```

Plain task, pooled over placements, densities, and depths:

| Prompt tokens | BF16 | FP8 | Answers differ |
| ---: | ---: | ---: | ---: |
| 512 | 348/360 | 346/360 | 5 |
| 1,024 | 337/360 | 332/360 | 17 |
| 2,048 | 318/360 | 319/360 | 24 |
| 4,096 | 302/360 | 277/360 | 75 |
| 8,192 | 226/360 | 189/360 | 116 |
| 16,384 | 196/360 | 175/360 | 131 |
| 32,752 | 147/360 | 110/360 | 176 |

- Accuracy falls with length and density with both caches, so this task is below the ceiling.
- FP8 lowers accuracy from 1,874/2,520 to 1,748/2,520 (−5.0 percentage points). It changes 544 answers: 173 prompts are correct only with BF16 and 47 only with FP8. The gap opens at 4,096 tokens.
- In 96 of the 173 losses FP8 gives another record's code, and in 92 of these the first digit already differs, so FP8 changes which record the model selects.
- Under the 80% rule, the effective context window across the six placement and density configurations is 1,024 to 4,096 tokens with BF16 and 512 to 2,048 with FP8. With 20 trials per cell, one or two prompts can move this metric.
- With the NOT FOUND instruction, FP8 changes the abstention decision on 323 of 2,520 prompts that contain the record and on 51 of 840 that do not.

Results: [sentence placement](results/yuheng-h100-two-pass-20261201/distractor-sentence), [token placement](results/yuheng-h100-two-pass-20261201/distractor-token), [summary](results/yuheng-h100-two-pass-20261201/README.md).

## 6. Simulated INT8 and INT4 caches

vLLM 0.10.1 offers no cache format below FP8. [kv_sim.py](kv_sim.py) simulates one in the same engine: before vLLM writes a layer's new keys and values to the BF16 cache, it quantizes a copy and writes the copy, while the current attention step keeps the unquantized values, as with FP8. Quantization is asymmetric round-to-nearest in groups of 32 channels per token and KV head, with the scale and minimum rounded to FP16. Keys are quantized after RoPE. The simulation measures accuracy only; memory is calculated, not measured. kv_sim.py stops if the quantizer did not see the prompt's keys, and the INT8 control checks that the simulation itself does not harm retrieval.

The single-needle task runs at 512, 4,096, 16,384, and 32,752 tokens × 5 depths (1%, 5%, 10%, 50%, 90%) × 20 trials, seed 2026, with all four formats in one container.

```bash
COMMON="--revision $MODEL_REV --gpu-dtype bfloat16 --lengths 512 4096 16384 32752 \
  --depths 0.01 0.05 0.1 0.5 0.9 --trials 20 --seed 2026 --logprobs 5 --task needle-sim"
python two_pass.py needle $COMMON --cache auto --output runs/needle-auto.jsonl
python two_pass.py needle $COMMON --cache fp8_e4m3 --output runs/needle-fp8_e4m3.jsonl
python kv_sim.py --bits 8 --group-size 32 needle $COMMON --output runs/needle-int8_sim.jsonl
python kv_sim.py --bits 4 --group-size 32 needle $COMMON --output runs/needle-int4_sim.jsonl
python compare.py runs/needle-auto.jsonl runs/needle-int4_sim.jsonl
```

| Format | 512 | 4,096 | 16,384 | 32,752 | Total | Cache size vs. BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 100/100 | 100/100 | 100/100 | 100/100 | 400/400 | 100% |
| FP8 | 100/100 | 100/100 | 100/100 | 99/100 | 399/400 | 50% |
| INT8 (sim) | 100/100 | 100/100 | 100/100 | 100/100 | 400/400 | 56% |
| INT4 (sim) | 64/100 | 15/100 | 13/100 | 3/100 | 95/400 | 31% |

- INT8 sim gives the same answer as BF16 on all 400 prompts, although its first-token log-probability differs on every prompt.
- INT4 sim loses 305 prompts and gains none. Accuracy depends on length much more than on depth: summed over lengths, every depth scores 15 to 22 of 80.
- 253 of the 305 wrong INT4 answers begin with the correct first digit and then repeat or corrupt digits (`2222222222222222` for 224906). The model usually finds the needle but cannot copy the code from the quantized cache. At 16,384 tokens and longer, 50 answers do not start with a digit at all.
- The INT4 result applies to this per-token scheme only. Other schemes, such as quantizing keys per channel, were not tested.

[Results](results/yuheng-h100-kv-sim-20261208/README.md)

## Limitations

- **One small model and synthetic tasks.** All retrieval uses Qwen2.5-0.5B-Instruct on synthetic archives. Larger models and natural text may behave differently.
- **Ceiling effects.** The single-needle, early-position, and missing-answer tasks are at or near the ceiling for BF16 and FP8, so they show that FP8 does no measurable harm there, not where it starts to fail. The distractor task and the INT4 simulation are the settings where cache precision matters.
- **Correlated trials.** Within each grid, the 20 trials reuse the same codes and archive text across lengths and depths, so prompts are not independent draws.
- **Memory and speed.** FP8 capacity comes from vLLM's cache block count. INT8 and INT4 footprints are calculated. Decode latency and throughput were not measured, and the MHA/GQA prefill times come from one session.
- **Quantization scope.** FP8 uses one scale per layer for keys and one for values. The simulated formats use one scale and minimum per group of 32. Only one INT4 scheme was tested.

## Contributions

- **Charles Zhang:** MHA/GQA benchmark on CPU and A100 (baseline.py, plot_baseline.py) and single-needle BF16/FP8 retrieval (needle.py, compare.py).
- **Logan Bledsoe:** distractor retrieval (distractor.py, distractor_summary.py), RTX 50-series support, and a reproduction of the retrieval pilot on an RTX 5090.
- **Yuheng Li:** early-position retrieval and the missing-answer control (missing_answer.py), and the simulated INT8/INT4 caches (kv_sim.py).

