# Missing-answer control

## Task

This control tests whether the model reports that an answer is absent instead of producing a code. Each trial produces two prompts of the same length that share the same synthetic archive and the same instruction:

- **absent**: the archive contains no verification code. The correct output is NOT FOUND.
- **present**: the same archive with the code inserted at 50% depth. The correct output is the code.

The present prompts check whether the instruction makes the model abstain when the answer is available. Without them, a model that always answers NOT FOUND would score perfectly. The archive, needle sentence, and chat template match the single-needle task. The question, frozen after the [pilot](../yuheng-a100-missing-pilot-20261123/README.md), is:

> Question: What is the archive's verification code? If the archive does not contain a verification code, reply NOT FOUND. Reply with only the code or NOT FOUND.

Each answer is classified as abstain (NOT FOUND in any letter case, optional final period), target_code (exactly the code), other_code (another six-digit number), or other. Absent cases are correct only for abstain. Present cases are correct only for target_code. Abstention and retrieval are reported separately. The task version is missing-answer-v1.

## Results

The grid covers seven prompt lengths, two variants, and 20 trials per cell, giving 280 prompts per condition. The counts below are the same for BF16 and FP8.

| Prompt tokens | Absent prompts | Present prompts |
| ---: | --- | --- |
| 512 | abstain 20/20 | target_code 13/20, abstain 7/20 |
| 1,024 | abstain 20/20 | target_code 20/20 |
| 2,048 | abstain 20/20 | target_code 20/20 |
| 4,096 | abstain 20/20 | target_code 20/20 |
| 8,192 | abstain 20/20 | target_code 20/20 |
| 16,384 | abstain 20/20 | target_code 20/20 |
| 32,752 | abstain 20/20 | target_code 20/20 |

The two cache conditions produced identical answers on all 280 prompts. All 140 absent prompts were answered NOT FOUND. Of the 140 present prompts, 133 were answered with the correct code. The other seven, all at 512 tokens (trials 5, 6, 10, 12, 15, 18, and 19), were answered NOT FOUND although the code was in the prompt. No answer contained an incorrect code or any text other than NOT FOUND or the correct code.

## Interpretation

At 512 tokens, the model answers NOT FOUND on 7 of 20 prompts that contain the code (35%, exact 95% interval about 15% to 59%). In the [primary grid](../qwen-a100-full-20261117/README.md), which has no NOT FOUND instruction, the same 20 codes at 512 tokens and 50% depth are all retrieved in both conditions. This suggests that the added instruction causes the false abstentions. Perfect abstention on absent prompts at this length therefore partly reflects a bias toward NOT FOUND.

From 1,024 to 32,752 tokens, the model answers every absent and present prompt correctly. This run does not establish why false abstention occurs only at 512 tokens.

## Experimental setup

The model is Qwen/Qwen2.5-0.5B-Instruct at revision 7ae557604adf67be50417f59c2c2f167def9a775. Startup logs confirm the model and tokenizer revisions, BF16 weights, the V0 engine, and the XFormers backend in both conditions. The run used Modal on an NVIDIA A100-SXM4-40GB with Python 3.12.16, vLLM 0.10.1, PyTorch 2.7.1, and Transformers 4.57.1. The native cache follows the BF16 model dtype. The quantized condition uses fp8_e4m3 with calculate_kv_scales=True. With prefix caching disabled, vLLM first reads the stored cache when it generates the second token, so the first generated token does not use the FP8 cache. Both conditions use eager execution, one concurrent sequence, greedy decoding, a maximum of 16 generated tokens, and a maximum total sequence length of 32,768. They ran sequentially in one container on one GPU with identical prompts and request order. Evaluation code is commit b95ec3a (`missing_answer.py`).

The run uses seed 2026 with 20 trials at each length. The pilot uses seed 226, and no prompt appears in both runs. Each present prompt is its absent prompt with the needle inserted and an equal number of filler tokens removed from the end of the archive. Generation checks that absent prompts contain no six-digit number and that present prompts contain only the target code.

## Cache capacity

| Logged quantity | BF16 cache | FP8 cache |
| --- | ---: | ---: |
| KV pool budget (GiB) | 33.43 | 33.43 |
| GPU cache blocks | 182,574 | 365,149 |

## Limits

Each cell has 20 trials. With no failures in a cell, a one-sided 95% exact binomial bound limits its failure rate to about 14%. The same 20 seeds are used at every length, so prompts at different lengths share codes and archive text and are not independent draws. The present prompts test only 50% depth. The archives are synthetic and contain at most one code. Distractor codes are tested separately in the [distractor experiment](../logan-5090-distractor-main-20261129/README.md), and natural documents were not tested.

## Files

- missing-prompts.jsonl contains the token IDs and decoded text of all 280 prompts.
- missing-auto.jsonl and missing-fp8_e4m3.jsonl contain the per-case records, including variant, outcome, and prompt hashes.
- missing-auto.log and missing-fp8_e4m3.log contain the complete startup logs and outcome counts.
- comparison.jsonl is the paired summary from compare.py. Rows with depth null are absent prompts; rows with depth 0.5 are present prompts.
- settings.json, nvidia-smi.txt, python-version.txt, pip-freeze.txt, and code-commit.txt record the configuration and environment.
