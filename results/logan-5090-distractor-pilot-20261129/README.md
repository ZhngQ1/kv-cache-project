# Distractor retrieval pilot

## Task

The archive holds several named records in one sentence format, each with its own six-digit code. The question asks for the code of one named record, so the other records are plausible wrong answers. Names are two words from fixed lists (1,024 combinations). The number of records, including the target, is `round(length × records-per-1k / 1000)`, which gives 2, 4, and 8 records at 512 tokens.

> The verification code for the Grove Meadow record is 224906.
>
> Question: What is the verification code for the Grove Meadow record? Reply with only the code.

The pilot runs every option of the main grid at 512 tokens:

- **Placement.** `sentence` puts records between whole filler sentences. `token` puts them at exact token offsets, as needle.py does, so records split filler sentences.
- **Task.** The plain task uses the question above. The NOT FOUND task adds "If the archive has no Grove Meadow record, reply NOT FOUND. Reply with only the code or NOT FOUND." and one prompt per trial in which the target record is absent.
- **Density.** 4, 8, and 16 records per 1,000 tokens.

Each answer is classified as target_code (exactly the requested code), distractor_code (exactly another record's code), other_code (any other answer with a six-digit number), abstain (NOT FOUND in any letter case, optional final period), or other. Present prompts are correct only for target_code. Absent prompts are correct only for abstain. The task version is distractor-v3.

## Results

Cells show BF16 / FP8.

| Placement | Records per 1,000 tokens | Plain, correct | NOT FOUND, present correct | NOT FOUND, present abstained | NOT FOUND, absent abstained |
| --- | ---: | --- | --- | --- | --- |
| sentence | 4 | 15/15 / 15/15 | 7/15 / 7/15 | 8/15 / 8/15 | 5/5 / 5/5 |
| sentence | 8 | 15/15 / 15/15 | 7/15 / 7/15 | 7/15 / 7/15 | 5/5 / 5/5 |
| sentence | 16 | 14/15 / 14/15 | 11/15 / 10/15 | 4/15 / 4/15 | 5/5 / 5/5 |
| token | 4 | 15/15 / 15/15 | 8/15 / 8/15 | 6/15 / 6/15 | 5/5 / 5/5 |
| token | 8 | 15/15 / 15/15 | 8/15 / 8/15 | 6/15 / 6/15 | 5/5 / 5/5 |
| token | 16 | 14/15 / 15/15 | 10/15 / 10/15 | 3/15 / 3/15 | 5/5 / 5/5 |

The two cache conditions gave different answers on 3 of 210 prompts, all at 16 records per 1,000 tokens. One case was correct only with BF16, one only with FP8, and one was wrong with both. The remaining errors on present prompts are false abstentions and distractor codes, identical in both conditions.

The plain task is near the ceiling at 512 tokens. The NOT FOUND instruction makes the model abstain on 34 of 90 prompts (38%) that contain the record. The [missing-answer control](../yuheng-a100-missing-20261130/README.md) also shows false abstentions at 512 tokens (7 of 20, 35%).

## First answer token

The saved log-probabilities show that the first generated token has identical top-5 log-probabilities in BF16 and FP8 on all 210 prompts. Later tokens differ slightly (mean absolute difference 0.006 across 993 compared tokens, largest 3.05).

This matches the vLLM 0.10.1 XFormers backend: with prefix caching disabled, the prompt pass attends over the freshly computed keys and values and only then writes them to the cache. The stored FP8 cache is first read when the second token is generated. In this configuration the choice between a code and NOT FOUND, and the first digit of the code, cannot depend on the cache dtype. This also applies to the earlier single-needle and missing-answer runs.

## Decision

The pipeline runs in every configuration and scoring behaves as intended. The protocol is frozen as piloted. The main grid uses the same options at seven lengths with 20 trials and seed 2026.

## Experimental setup

The model is Qwen/Qwen2.5-0.5B-Instruct at revision 7ae557604adf67be50417f59c2c2f167def9a775. The run used a local NVIDIA GeForce RTX 5090 with Python 3.12.13, vLLM 0.10.1, PyTorch 2.7.1+cu128, Transformers 4.57.1, and xformers 0.0.31, with BF16 weights, the V0 engine, and the XFormers backend. The native cache follows the BF16 model dtype. The quantized condition uses fp8_e4m3 with calculate_kv_scales=True. Both use eager execution, one concurrent sequence, disabled prefix caching, greedy decoding, a maximum of 16 generated tokens, and a maximum total sequence length of 528. Each BF16/FP8 pair ran sequentially on the one GPU with identical prompts and request order. Evaluation code is commit 1f73405 (`distractor.py`).

The run uses seed 226 with five trials and depths of 10%, 50%, and 90%. Each of the 12 configurations has 15 present prompts, and the NOT FOUND configurations add 5 absent prompts, giving 210 prompts per condition. Distractor positions are random and stay fixed across the depths of a trial.

Three settings differ from the A100 reference configuration. See the [reproduction](../logan-5090-repro-20261129/README.md) for the first two.

- PyTorch is the CUDA 12.8 build, which the RTX 5090 requires.
- The xformers FlashAttention-3 kernel is disabled, because it returns wrong values on this GPU.
- gpu_memory_utilization is 0.8 in both conditions, because the GPU also drives the desktop.

## Cache capacity

| Logged quantity | BF16 cache | FP8 cache |
| --- | ---: | ---: |
| KV pool budget (GiB) | 24.04 | 24.04 |
| GPU cache blocks | 131,277 | 262,554 |

## Limits

Each cell has five trials at one length. The three prompts with differing answers do not support a conclusion about either cache. Before this pilot, exploratory runs on seed 226 with token placement were used to choose the density values and the scaling of record count with length. They are not reported, and the main grid uses a fresh seed.

## Files

Run names are `<placement>-d<density>` for the plain task and `<placement>-notfound-d<density>` for the NOT FOUND task.

- `<run>-auto.jsonl` and `<run>-fp8_e4m3.jsonl` contain the per-case records. `distractors` lists each distractor's code and start token. `answer_token_ids` and `answer_logprobs` hold the generated tokens and, per token, the top candidates as [token ID, text, log-probability].
- `<run>-auto.log` and `<run>-fp8_e4m3.log` contain the complete startup logs and outcome counts.
- `<run>-comparison.jsonl` is the paired summary from compare.py. Rows with depth null are absent prompts.
- `prompts/<run>-prompts.jsonl` contains the token IDs and decoded text of every prompt.
- accuracy-summary.csv is written by `distractor_summary.py` and has one row per configuration and depth.
- settings.json, nvidia-smi.txt, python-version.txt, pip-freeze.txt, and code-commit.txt record the configuration and environment.
