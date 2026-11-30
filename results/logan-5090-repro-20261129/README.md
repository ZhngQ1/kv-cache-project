# Reproduction of the Qwen A100 pilot on an RTX 5090

This run repeats the 512-token pilot in [qwen-a100-pilot-20261117](../qwen-a100-pilot-20261117/README.md) on a different GPU model before the distractor experiments. It is the paired pilot the team plan requires on any GPU other than the A100. It is not part of the follow-up results.

## Results

Both cache conditions achieve 15/15 exact matches. Each of three depths (10%, 50%, 90%) contains five paired trials with seed 226, as in the original pilot.

| Depth | Native BF16 hits | FP8 hits |
| --- | ---: | ---: |
| 10% | 5/5 | 5/5 |
| 50% | 5/5 | 5/5 |
| 90% | 5/5 | 5/5 |

Compared case by case with the original pilot, all 15 prompt hashes match in each condition, and all 15 generated answers are identical in each condition. The paired BF16/FP8 difference is zero, with no lost or gained cases.

## Environment

The run used a local NVIDIA GeForce RTX 5090 (32 GB, driver 580.159.03) that also drives the desktop. The software is Python 3.12.13, vLLM 0.10.1, Transformers 4.57.1, xformers 0.0.31, the V0 engine, and the XFormers backend. Startup logs confirm Qwen/Qwen2.5-0.5B-Instruct at revision 7ae557604adf67be50417f59c2c2f167def9a775, BF16 weights, and a maximum sequence length of 528. The native cache follows the BF16 model dtype. The FP8 condition uses fp8_e4m3 with calculate_kv_scales=True. Both conditions ran sequentially on the one GPU. Evaluation code is commit 1f73405 (`needle.py`).

Two things differ from the A100 reference configuration:

- **PyTorch build.** The RTX 5090 needs PyTorch 2.7.1+cu128. The reference used 2.7.1+cu126.
- **Attention kernel.** On this GPU, xformers 0.0.31 selects its FlashAttention-3 kernel, which returns wrong values. With it, every answer was `!!!!!!!!!!!!!!!!` and the score was 0/15. `needle.py` now disables that kernel on GPUs newer than Hopper, and xformers falls back to its other kernels, which return correct values. The A100 code path is unchanged.

## Cache capacity

| Logged quantity | This run, BF16 | This run, FP8 | Original pilot, BF16 | Original pilot, FP8 |
| --- | ---: | ---: | ---: | ---: |
| KV pool budget (GiB) | 27.17 | 27.17 | 34.50 | 34.50 |
| GPU cache blocks | 148,400 | 296,800 | 188,409 | 376,819 |

The pool is smaller because the card has less memory than the A100. FP8 again provides twice the block count of BF16 at the same budget.

## Interpretation

Identical prompts and identical answers indicate that this environment reproduces the reference configuration for retrieval accuracy at this scale. The check covers 15 short prompts, so it does not show that the two GPUs agree on every longer prompt. The distractor runs used this environment. Logs end with a process-group shutdown warning after successful scoring, as in the original runs.

## Files

- repro-auto.jsonl and repro-fp8_e4m3.jsonl contain the per-case records.
- repro-auto.log and repro-fp8_e4m3.log contain the complete startup and completion logs.
- comparison.jsonl is the paired summary from compare.py.
- settings.json records the configuration, GPU model, and code commit.
- nvidia-smi.txt, python-version.txt, and pip-freeze.txt record the environment.
- code-commit.txt records the evaluation code commit.
