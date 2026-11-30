# Distractor retrieval, main grid

## Task

The archive holds many named records in one sentence format, each with its own six-digit code. The question asks for the code of one named record, so every other record is a plausible wrong answer. Names are two words from fixed lists (1,024 combinations). The number of records, including the target, is `round(length × records-per-1k / 1000)`, which ranges from 2 records (512 tokens, 4 per 1,000) to 524 records (32,752 tokens, 16 per 1,000).

> The verification code for the Grove Meadow record is 224906.
>
> Question: What is the verification code for the Grove Meadow record? Reply with only the code.

The grid crosses the following options. It was frozen after the [pilot](../logan-5090-distractor-pilot-20261129/README.md).

| Axis | Values |
| --- | --- |
| Prompt tokens | 512, 1,024, 2,048, 4,096, 8,192, 16,384, 32,752 |
| Records per 1,000 tokens | 4, 8, 16 |
| Target depth | 10%, 50%, 90% |
| Placement | `sentence`: records between whole filler sentences. `token`: records at exact token offsets, as in needle.py, so records split filler sentences |
| Task | Plain, and NOT FOUND, which allows the answer NOT FOUND and adds one prompt per trial without the target record |
| Trials, seed | 20, seed 2026 |

Each answer is classified as target_code (exactly the requested code), distractor_code (exactly another record's code), other_code (any other answer with a six-digit number), abstain (NOT FOUND in any letter case, optional final period), or other. Present prompts are correct only for target_code. Absent prompts are correct only for abstain. The task version is distractor-v3.

## Plain task

Across 2,520 prompts, BF16 retrieves 1,868 (74.1%) and FP8 retrieves 1,840 (73.0%). Unlike the single-needle task, this task is below the ceiling, and accuracy falls with prompt length and with density. Cells show BF16 / FP8 correct out of 60.

Sentence placement:

| Prompt tokens | 4 per 1,000 | 8 per 1,000 | 16 per 1,000 |
| ---: | --- | --- | --- |
| 512 | 60 / 60 | 57 / 57 | 57 / 57 |
| 1,024 | 56 / 56 | 57 / 57 | 53 / 52 |
| 2,048 | 52 / 52 | 57 / 56 | 50 / 49 |
| 4,096 | 57 / 56 | 50 / 48 | 43 / 42 |
| 8,192 | 44 / 44 | 37 / 37 | 29 / 27 |
| 16,384 | 41 / 40 | 33 / 34 | 20 / 19 |
| 32,752 | 32 / 31 | 28 / 25 | 14 / 11 |

Token placement:

| Prompt tokens | 4 per 1,000 | 8 per 1,000 | 16 per 1,000 |
| ---: | --- | --- | --- |
| 512 | 60 / 60 | 59 / 59 | 56 / 55 |
| 1,024 | 57 / 57 | 56 / 56 | 59 / 59 |
| 2,048 | 56 / 56 | 58 / 58 | 47 / 46 |
| 4,096 | 53 / 54 | 52 / 51 | 45 / 43 |
| 8,192 | 39 / 39 | 40 / 40 | 34 / 34 |
| 16,384 | 41 / 39 | 35 / 37 | 29 / 27 |
| 32,752 | 31 / 31 | 18 / 18 | 16 / 11 |

![Plain task accuracy by prompt length](accuracy-plain.png)

### BF16 against FP8

Pooled over placements, densities, and depths (360 prompts per length):

| Prompt tokens | BF16 correct | FP8 correct | Answers differ | Correct only with BF16 | Correct only with FP8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 349 | 348 | 2 | 1 | 0 |
| 1,024 | 338 | 337 | 3 | 1 | 0 |
| 2,048 | 320 | 317 | 14 | 4 | 1 |
| 4,096 | 300 | 294 | 27 | 7 | 1 |
| 8,192 | 223 | 221 | 57 | 3 | 1 |
| 16,384 | 199 | 196 | 69 | 7 | 4 |
| 32,752 | 139 | 127 | 138 | 17 | 5 |
| All | 1,868 | 1,840 | 310 | 40 | 12 |

The two caches give different answers on 310 prompts (12.3%), rising from under 1% at 512 tokens to 38% at 32,752 tokens. Most of these are different wrong answers. Correctness changes on 52 prompts: 40 are correct only with BF16 and 12 only with FP8. The net loss with FP8 is 28 prompts, or 1.1 percentage points, and it is largest at 32,752 tokens (3.3 points) and at 16 records per 1,000 tokens (23 lost, 3 gained, against 6 and 2 at 4 per 1,000).

An exact sign test on the 52 discordant prompts gives p = 0.0001, but the prompts are not independent: the 20 trials reuse target codes across lengths, densities, and placements, and the three depths of a trial share an archive. Treating each of the 20 trials as one unit, 13 trials show a net loss with FP8, 2 a net gain, and 5 no change (sign test p = 0.007). The direction is consistent, and the size of the effect is small.

When FP8 changes an answer, the first token is unaffected (see below), and the two answers first differ at the second generated token in 148 of the 310 cases. FP8 errors shift toward codes that are not in the prompt:

| Outcome | BF16 | FP8 |
| --- | ---: | ---: |
| target_code | 1,868 | 1,840 |
| distractor_code | 453 | 418 |
| other_code | 151 | 216 |
| other | 48 | 46 |

Of the 40 prompts correct only with BF16, the FP8 answer is other_code in 25, distractor_code in 12, and other in 3.

### Effective context window

Using the rule that every depth must reach 80% at a length and at all shorter lengths, the effective context window on this task is 1,024 or 2,048 tokens, depending on placement and density. It is the same for BF16 and FP8 in all six configurations.

| Placement | Records per 1,000 tokens | BF16 | FP8 |
| --- | ---: | ---: | ---: |
| sentence | 4 | 1,024 | 1,024 |
| sentence | 8 | 2,048 | 2,048 |
| sentence | 16 | 1,024 | 1,024 |
| token | 4 | 2,048 | 2,048 |
| token | 8 | 2,048 | 2,048 |
| token | 16 | 1,024 | 1,024 |

### Depth, placement, and density

Records near the end of the archive are much easier to retrieve at long lengths. BF16 correct out of 120 per cell, pooled over placements and densities:

| Prompt tokens | 10% depth | 50% depth | 90% depth |
| ---: | ---: | ---: | ---: |
| 512 | 119 | 112 | 118 |
| 1,024 | 113 | 106 | 119 |
| 2,048 | 105 | 98 | 117 |
| 4,096 | 97 | 90 | 113 |
| 8,192 | 61 | 65 | 97 |
| 16,384 | 33 | 74 | 92 |
| 32,752 | 34 | 20 | 85 |

Placement has little effect: BF16 retrieves 927 of 1,260 with sentence placement and 941 of 1,260 with token placement. Density has a clear effect: BF16 retrieves 679, 637, and 552 of 840 at 4, 8, and 16 records per 1,000 tokens.

## NOT FOUND task

Pooled over placements and densities. Present prompts number 360 per length and absent prompts 120 per length.

| Prompt tokens | Present, correct (BF16 / FP8) | Present, abstained (both) | Absent, abstained (both) |
| ---: | --- | ---: | ---: |
| 512 | 203 / 203 | 118 | 114 |
| 1,024 | 214 / 211 | 95 | 114 |
| 2,048 | 171 / 172 | 119 | 112 |
| 4,096 | 73 / 72 | 257 | 115 |
| 8,192 | 50 / 50 | 271 | 117 |
| 16,384 | 74 / 69 | 167 | 85 |
| 32,752 | 76 / 74 | 31 | 20 |
| All | 861 / 851 | 1,058 | 677 |

![NOT FOUND task, record present](accuracy-notfound-present.png)

![NOT FOUND task, record absent](accuracy-notfound-absent.png)

The instruction makes the model abstain on 42% of the prompts that contain the record, and retrieval falls to 34% (BF16) against 74% on the plain task. False abstention peaks at 4,096 and 8,192 tokens. At 32,752 tokens the model rarely abstains at all, including on absent prompts, where it answers NOT FOUND on only 20 of 120 and otherwise gives a code, usually a distractor's.

BF16 and FP8 abstain on exactly the same prompts in every cell, which follows from the first-token result below. On present prompts, 17 are correct only with BF16 and 7 only with FP8. Answers differ on 220 present and 71 absent prompts.

## First answer token

The first generated token has identical top-5 log-probabilities in BF16 and FP8 on all 5,880 prompts. In the vLLM 0.10.1 XFormers backend with prefix caching disabled, the prompt pass attends over the freshly computed keys and values and only then writes them to the cache, so the stored FP8 cache is first read when the second token is generated. In this configuration the choice between a code and NOT FOUND, and the first digit of the code, cannot depend on the cache dtype. The same applies to the earlier single-needle and missing-answer runs.

From the second token on, the caches differ, and the difference grows with prompt length. Mean absolute difference in the log-probability of the BF16 token, over answer positions that both runs reached with the same preceding tokens (plain task):

| Prompt tokens | 512 | 1,024 | 2,048 | 4,096 | 8,192 | 16,384 | 32,752 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean absolute difference | 0.003 | 0.004 | 0.016 | 0.033 | 0.067 | 0.076 | 0.169 |

## Interpretation

With distractors, retrieval is no longer at the ceiling, and a difference between the caches becomes measurable. FP8 changes about one answer in eight and costs about one percentage point of accuracy overall, concentrated in the longest prompts and the densest archives. It does not change the effective context window under the 80% rule, because the model's own retrieval limit on this task is reached at 1,024 to 2,048 tokens, well before FP8 has a visible effect.

Because the first token never reads the quantized cache in this configuration, these results measure the effect of FP8 on the second and later answer tokens only. A configuration that reads the prompt back from the quantized cache, such as one with prefix caching or multi-turn reuse, could show a larger effect and was not tested.

## Experimental setup

The model is Qwen/Qwen2.5-0.5B-Instruct at revision 7ae557604adf67be50417f59c2c2f167def9a775. The run used a local NVIDIA GeForce RTX 5090 with Python 3.12.13, vLLM 0.10.1, PyTorch 2.7.1+cu128, Transformers 4.57.1, and xformers 0.0.31, with BF16 weights, the V0 engine, and the XFormers backend. The native cache follows the BF16 model dtype. The quantized condition uses fp8_e4m3 with calculate_kv_scales=True. Both use eager execution, one concurrent sequence, disabled prefix caching, greedy decoding, a maximum of 16 generated tokens, and a maximum total sequence length of 32,768. Each BF16/FP8 pair ran sequentially on the one GPU with identical prompts and request order. Evaluation code is commit 1f73405 (`distractor.py`).

Each of the 12 configurations has 420 present prompts, and the six NOT FOUND configurations add 140 absent prompts, giving 5,880 prompts per condition. Distractor positions are random and stay fixed across the depths of a trial. Generation checks that each record appears exactly once and that the prompt holds no other six-digit number. With sentence placement, prompts are up to 15 tokens shorter than the nominal length.

Three settings differ from the A100 reference configuration. See the [reproduction](../logan-5090-repro-20261129/README.md) for the first two.

- PyTorch is the CUDA 12.8 build, which the RTX 5090 requires.
- The xformers FlashAttention-3 kernel is disabled, because it returns wrong values on this GPU.
- gpu_memory_utilization is 0.8 in both conditions, because the GPU also drives the desktop.

## Cache capacity

| Logged quantity | BF16 cache | FP8 cache |
| --- | ---: | ---: |
| KV pool budget (GiB) | 22.95 | 22.95 |
| GPU cache blocks | 125,312 | 250,624 |

## Limits

- The run covers one model and one quantized format.
- The 20 trials per cell share target codes across lengths, densities, and placements, so cells are not independent samples.
- Record spacing is random. The number of distractors near the target is not controlled.
- Names, codes, and filler are synthetic. Natural documents were not tested.
- Before the pilot, exploratory runs on seed 226 with token placement were used to choose the density values and the scaling of record count with length. They are not reported. The pilot and this grid were run after the protocol was fixed, and this grid uses a fresh seed.

## Files

Run names are `<placement>-d<density>` for the plain task and `<placement>-notfound-d<density>` for the NOT FOUND task.

- `<run>-auto.jsonl` and `<run>-fp8_e4m3.jsonl` contain the per-case records. `distractors` lists each distractor's code and start token. `answer_token_ids` and `answer_logprobs` hold the generated tokens and, per token, the top candidates as [token ID, text, log-probability].
- `<run>-auto.log` and `<run>-fp8_e4m3.log` contain the complete startup logs and outcome counts.
- `<run>-comparison.jsonl` is the paired summary from compare.py. Rows with depth null are absent prompts.
- accuracy-summary.csv and the accuracy figures are written by `distractor_summary.py --plots`. The CSV has one row per configuration, length, and depth.
- prompt-files.sha256 lists the SHA-256 of each prompt dump. The dumps total 498 MB and are not in the repository. `distractor.py --dump-prompts` regenerates them, and every per-case record holds its prompt hash.
- settings.json, nvidia-smi.txt, python-version.txt, pip-freeze.txt, and code-commit.txt record the configuration and environment.
