# KV Cache Optimization

This course project measures how grouped-query attention (GQA) changes KV cache growth and how cache quantization affects retrieval from long prompts. CPU measurements and vLLM FP8 retrieval runs have been completed. The team plan below assigns the remaining follow-ups, writing, and presentation work.

> **Note: FP8 retrieval results were rerun.** In the original GPU runs (vLLM 0.10.1, V0, XFormers, prefix caching disabled), the prompt pass attends over the full-precision keys and values and only writes the FP8 copy to the cache. The first generated token is sampled from that pass, so it never read the FP8 cache. Only later tokens did. For this task, the first token decides whether the model answers or abstains, and which record's code it gives. All retrieval experiments (single needle, early position, missing answer, distractor) were rerun on an H100 with [two_pass.py](two_pass.py), so that every answer token reads the FP8 cache. The results below are from the rerun ([results](results/yuheng-h100-two-pass-20261201/README.md)). The original runs are kept for reference. See [section 3](#first-answer-token-and-the-two-pass-runner).

## Proposed revised team responsibilities

This proposal accounts for completed work as well as remaining tasks. Each member owns an experiment, writes the corresponding paper sections, prepares their presentation material, and speaks for approximately one third of the talk.

### Completed work

Charles has completed the controlled CPU MHA/GQA baseline, the A100 FP16 benchmark with 20 repeats per condition, and the Qwen BF16/FP8 retrieval evaluation. The primary retrieval grid covers seven prompt lengths from 512 to 32,752 tokens, three depths, and 20 trials per cell. Both cache conditions achieve 420/420 exact matches, in the original runs and in the two-pass rerun. Experiment setup, result verification, and figure preparation are part of this contribution.

- [A100 MHA/GQA results](results/charles-a100-fp16-20repeats/README.md)
- [Qwen pilot](results/qwen-a100-pilot-20261117/README.md)
- [Primary retrieval grid](results/qwen-a100-full-20261117/README.md)
- [Long-context extension and combined results](results/qwen-a100-long-20261117/README.md)

Yuheng has completed the early-position retrieval grid, the missing-answer control, and the two-pass rerun of all retrieval experiments on an H100. With the needle at 1% and 5% depth in prompts of 4,096 to 32,752 tokens, BF16 achieves 120/120 exact matches and FP8 119/120. In the missing-answer control, which covers seven lengths from 512 to 32,752 tokens, both conditions answer NOT FOUND on all 140 prompts without a code. On the paired prompts that contain the code, both conditions retrieve 129/140 and answer NOT FOUND on the other 11, all at 512 tokens. FP8 changes 4 of the 280 answers, all between a code and NOT FOUND at 512 tokens, two in each direction.

- [Two-pass rerun of all retrieval experiments (H100)](results/yuheng-h100-two-pass-20261201/README.md)
- [Missing-answer pilot](results/yuheng-a100-missing-pilot-20261123/README.md)
- [Early-position retrieval, original run](results/yuheng-a100-early-20261130/README.md)
- [Missing-answer control, original run](results/yuheng-a100-missing-20261130/README.md)

Logan has completed the reproduction on an RTX 5090 and the distractor retrieval experiment. The reproduction matches all 15 prompts and answers of the Qwen pilot in both cache conditions. With distractor records, retrieval is below the ceiling. In the two-pass rerun, BF16 retrieves 1,874 of 2,520 plain-task prompts and FP8 retrieves 1,748 (−5.0 percentage points). The caches give different answers on 544 prompts, with 173 correct only with BF16 and 47 only with FP8. The gap grows with prompt length. Most FP8 losses give another record's code. With the NOT FOUND instruction, FP8 changes the abstention decision on 323 of 2,520 prompts that contain the record and on 51 of 840 that do not. Saved log-probabilities from the original runs showed that the first generated token was identical in both conditions on every prompt. That finding led to the rerun. In the original runs FP8 lowered plain-task accuracy by only 1.1 percentage points.

- [RTX 5090 reproduction](results/logan-5090-repro-20261129/README.md)
- [Distractor pilot](results/logan-5090-distractor-pilot-20261129/README.md)
- [Distractor main grid, original run](results/logan-5090-distractor-main-20261129/README.md)

### Ownership

| Owner | Experimental contribution | Paper contribution | Presentation contribution |
| --- | --- | --- | --- |
| Charles | Own the completed MHA/GQA measurements and shared BF16/FP8 baseline. Finalize memory figures, explain measurement boundaries, and document the existing setup. | Draft the common experimental setup and MHA/GQA methods/results. Cover GQA and MQA in related work. | Explain the research question, KV formula, controlled comparison, and measured memory savings. |
| Logan Bledsoe | Independently reproduce a small BF16/FP8 subset, then own retrieval with plausible distractor codes. Implement the revised fixture, run both cache settings, and analyze paired outcomes. | Draft quantized-cache methods/results and the distractor experiment. Cover cache quantization and PagedAttention in related work. | Explain FP8 settings, cache capacity, and retrieval with distractors. |
| Yuheng | Own the completed early-position retrieval and missing-answer control with its paired present-answer prompts. Review scoring and failures. | Draft evaluation details, early-position and missing-answer methods/results, effective-context analysis, limitations, and a conclusion draft. Cover StreamingLLM and H₂O in related work. | Explain reliability, effective context, the ceiling effect, abstention bias in the missing-answer control, and limitations. |

### Logan's follow-up experiment

Use an archive containing several named records with different six-digit codes. Ask for the code of one specified record, and give distractor records the same format as the target. Exactly one record must match the requested name. Verify that the expected code appears only in its target record.

Start with a 512-token pilot at 10%, 50%, and 90% depth using five trials per depth and both BF16 and FP8. Freeze the prompt and scoring after reviewing the pilot. A bounded main grid is 512, 4,096, 16,384, and 32,752 tokens, three depths, and ten fresh trials per cell, giving 120 cases per condition. Keep the existing checkpoint and runtime configuration. Label this as a separate retrieval task.

The completed experiment extends this plan. It uses the seven lengths of the primary grid with 20 trials, scales the number of records with prompt length at three densities, runs two record placements, and adds a NOT FOUND variant, giving 5,880 cases per condition. The pilot covers the same options at 512 tokens. See [section 5](#5-distractor-retrieval).

Logan's follow-up requires changes to fixture generation and scoring beyond the current needle.py CLI. Each owner should keep the new task clearly identified and save the exact prompts or token IDs, settings, and scoring code with their results. Full accuracy is a valid outcome. Define the protocol before the main run and report all frozen cells.

### GPU and environment consistency

For each experiment, run the native BF16 and FP8 conditions sequentially on the same GPU in the same Colab allocation, using the same isolated environment. A100-SXM4-40GB is the validated reference GPU. Logan and C may use different GPU models for their respective accuracy experiments, provided each BF16/FP8 pair stays on one GPU and the hardware is recorded. Run a small paired pilot on any alternative GPU before the main sweep.

If a Colab interruption leads to a different GPU or rebuilt environment, start a new run directory and rerun both cache conditions for that comparison. Preserve earlier results and identify their run separately. Cross-GPU accuracy results should be labeled by hardware. Direct latency and peak-memory comparisons require matching GPU models, software, workloads, and measurement settings.

Use the following reference configuration for Logan's and C's retrieval experiments.

| Setting | Validated reference |
| --- | --- |
| Model | Qwen/Qwen2.5-0.5B-Instruct |
| Model and tokenizer revision | 7ae557604adf67be50417f59c2c2f167def9a775 |
| Python | 3.12, in the isolated qwen-env environment |
| vLLM | 0.10.1 |
| PyTorch build | 2.7.1+cu126 |
| Transformers | 4.57.1 |
| Engine | V0, with VLLM_USE_V1=0 |
| Attention backend | XFormers, with VLLM_ATTENTION_BACKEND=XFORMERS |
| Model weight dtype in both conditions | bfloat16 |
| Native KV cache | auto, following the BF16 model dtype |
| Quantized KV cache | fp8_e4m3, with calculate_kv_scales=True |
| Generation | Greedy, temperature=0, maximum 16 output tokens |
| Execution | enforce_eager=True, max_num_seqs=1. Original runs: enable_prefix_caching=False. Two-pass rerun: enable_prefix_caching=True through two_pass.py |
| GPU | Original runs: A100-SXM4-40GB (RTX 5090 for the distractor experiment). Two-pass rerun: H100 80GB HBM3 |
| GPU memory utilization | 0.90 in both conditions |
| Engine sequence limit | Same for both conditions in a sweep, covering the longest prompt plus 16 output tokens |

Within a BF16/FP8 pair, keep the prompt token IDs, trial seeds, context lengths, insertion depths, generation settings, scoring rules, and request order identical. The intended treatment is KV cache precision and its associated FP8 scale calculation. Each follow-up may define its own prompt and seed set. Freeze these after its pilot and use fresh seeds for its main evaluation. For the 32,768-token context budget, the longest prompt is 32,752 tokens when reserving 16 output tokens.

Keep the GPU retrieval environment separate from the CPU requirements.txt environment. Save the following with every run.

- settings.json with GPU model, model/tokenizer SHA, task version, seeds, grid, engine options, cache dtype, and scale policy.
- The output of nvidia-smi, Python version, and pip freeze from the isolated environment, including the PyTorch CUDA build.
- The exact evaluation script version, prompts or token IDs, per-case answers and scores, and input hashes.
- Complete startup logs for both conditions, showing the resolved model/tokenizer revisions, weight dtype, engine, attention backend, KV dtype, and cache capacity.
- The paired comparison summary. Use compare.py for its supported checks and review settings and startup logs for the remaining configuration details.

### Review and integration

- Charles reviews Logan's experiment configuration and paired results.
- Logan reviews Yuheng's prompt construction, missing-answer controls, and scoring.
- Yuheng reviews Charles's memory calculations, figure labels, and written claims.
- Each owner contributes their own figures, methods text, result interpretation, and presentation material.
- All three review the abstract and final conclusion, verify references, and rehearse transitions. Rotate the final integration work across the paper, figures, and presentation.

### Milestones

| Date | Deliverable |
| --- | --- |
| Nov 18 | Agree on names and ownership. Logan and Yuheng reproduce a small subset and freeze follow-up pilots. Charles shares the completed setup and result notes. |
| Nov 19–24 | Complete the bounded follow-ups and each owner's first methods/results draft. |
| Nov 25–28 | Cross-review data, scoring, figures, and related work. |
| Nov 29–30 | Finalize presentation material and rehearse with approximately equal speaking time. |
| Dec 3 | Course presentation, using the planning date from the prior course discussion. |
| Dec 4–9 | Address feedback, finish paper integration, and complete a joint reproducibility check. |
| Dec 10 | Submit the final paper. |

## Quick start

From the repository root, create an isolated environment with Python 3.12 or 3.13. The offline checks were verified on ARM64 macOS with Python 3.13.5, PyTorch 2.9.1, and Transformers 4.57.1.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p runs

python baseline.py --lengths 128 512 1024 2048 4096 8192 > runs/mha-gqa-cpu.jsonl
python smoke_test.py
```

- `baseline.py` measures cache bytes and prefill time for MHA and GQA.
- `needle.py` runs token-matched retrieval cases at configurable needle depths and records per-case results.
- `missing_answer.py` runs the missing-answer control with paired absent and present prompts.
- `distractor.py` runs retrieval among named distractor records, with an optional NOT FOUND variant.
- `distractor_summary.py` summarizes paired distractor runs and plots accuracy by prompt length.
- `int8_cache.py` implements CPU INT8 cache storage with FP32 scales and dequantization for attention.
- `compare.py` checks paired inputs and summarizes accuracy by prompt length and needle depth.
- `smoke_test.py` checks the CPU retrieval, missing-answer, and distractor pipelines offline with a random local Qwen2 fixture.
- `cpu-baseline.jsonl` contains the 36 measured runs. The `runs/` directory is ignored by Git. Share new raw results and logs with the team after each run.

## 1. MHA vs. GQA

The controlled benchmark compares two randomly initialized Llama models. Both use four layers, eight query heads, head dimension 32, FP32, batch size 1, identical input IDs, and the same attention backend. The changed configuration is the number of KV heads, which also changes the size of the K/V projections. The script warms up each length once, then measures three repeats.

The dense KV payload in bytes is `2 × batch × layers × tokens × KV heads × head dimension × bytes per element`. The script sums the actual K/V tensor bytes and checks them against this formula on every run. Use decimal GB (1 GB = 10⁹ bytes).

| Prompt tokens | MHA, 8 KV heads (GB) | GQA, 2 KV heads (GB) |
| ---: | ---: | ---: |
| 1,024 | 0.008389 | 0.002097 |
| 4,096 | 0.033554 | 0.008389 |
| 8,192 | 0.067109 | 0.016777 |

Measured slopes were 8,192 and 2,048 bytes per token, respectively. The 75% reduction applies to the KV tensor payload. Report allocator peak memory and prefill time as separate metrics. The prefill timer covers the model body forward pass and excludes tokenization, the LM head, and generation.

On a compatible CUDA runtime with the baseline dependencies installed, run:

```bash
nvidia-smi
python baseline.py --device cuda --dtype float16 \
  --lengths 128 512 1024 2048 4096 8192 > runs/mha-gqa-cuda.jsonl
```

Keep CPU FP32 and CUDA FP16 results labeled by device and dtype. On CUDA the script records both absolute peak allocation and the increase over the allocation immediately before the forward pass. The absolute peak includes model weights and temporary forward tensors.

## 2. CPU retrieval pilot

Use [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) from a machine that can reach Hugging Face, or supply a local checkpoint with `--model`. Use the same checkpoint and tokenizer in both conditions. Replace the value below with the full Hub commit SHA. Use new output names when repeating a run.

```bash
MODEL_REV=REPLACE_WITH_MODEL_COMMIT_SHA
for cache in fp32 int8; do
  python needle.py --revision "$MODEL_REV" --cache "$cache" \
    --lengths 512 --trials 5 --output "runs/pilot-${cache}.jsonl" || break
done
python compare.py runs/pilot-fp32.jsonl runs/pilot-int8.jsonl
```

Review the 15 cases before expanding the grid. If the FP32 baseline scores below 12/15, inspect the prompts, generated answers, and scoring. If the small model still struggles, repeat both conditions with [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and its matching revision.

For the full experiment, use prompt lengths of 512, 1,024, 2,048, 4,096, and 8,192 tokens, with 20 paired trials at each of three needle depths (10%, 50%, and 90%). Use a fresh seed for the full run, such as `--seed 2026`. If time is tight, finish the paired runs at 512, 2,048, and 4,096 tokens first. Length includes the chat template and question. Depth is the needle's insertion point as a fraction of the filler tokens. Generation is greedy with up to 16 new tokens. An answer counts as correct if it contains only the target code after trimming surrounding whitespace and an optional final period.

Report exact-match counts, percentage-point differences, and the number of paired cases lost or gained by quantization. As a working definition of effective context window, report the longest tested length for which all three depths achieve at least 80% exact match at that length and every shorter tested length. Also show accuracy by depth, especially near the beginning of the prompt.

The CPU INT8 implementation includes scale bytes in the stored-cache measurement. It dequantizes before attention and creates temporary tensors. Treat the payload measurement and retrieval accuracy as the reported outcomes. The offline smoke test verifies both code paths with random weights. Pretrained CPU FP32/INT8 retrieval accuracy remains unmeasured. The completed GPU BF16/FP8 results are linked above.

## 3. GPU FP8 pilot

Use a separate Linux GPU environment with a compatible vLLM build. The script targets vLLM 0.10.1. On CUDA, install `requirements-vllm.txt` in that environment. For ROCm, use a compatible build or container. Check the GPU and selected attention backend before committing to the full sweep. [vLLM FP8 documentation](https://docs.vllm.ai/en/v0.10.1/features/quantization/quantized_kvcache.html)

```bash
nvidia-smi  # NVIDIA environments
mkdir -p runs
MODEL_REV=REPLACE_WITH_MODEL_COMMIT_SHA
for cache in auto fp8_e4m3; do
  python needle.py --revision "$MODEL_REV" --cache "$cache" --gpu-dtype bfloat16 \
    --lengths 512 --trials 5 --output "runs/pilot-${cache}.jsonl" \
    > "runs/vllm-${cache}.log" 2>&1 || break
done
python compare.py runs/pilot-auto.jsonl runs/pilot-fp8_e4m3.jsonl
```

Use `--gpu-dtype float16` for both conditions if the GPU requires it. Keep both runs on the same GPU, with identical model weights, prompts, vLLM version, and generation settings. Record the resolved cache dtype, scale policy, attention backend, and KV capacity from the logs. If the backend changes with the cache setting, report the result as a comparison of two vLLM configurations. Distinguish theoretical payload and actual cache capacity from total GPU allocation, which can include a preallocated cache pool. GPU FP8 has been verified on A100 using vLLM 0.10.1, V0, and XFormers, with BF16 model weights, in the original runs. The two-pass rerun used an H100 (see [below](#first-answer-token-and-the-two-pass-runner)). See the result links above. needle.py and missing_answer.py set VLLM_USE_V1=0 and VLLM_ATTENTION_BACKEND=XFORMERS unless the environment already defines them.

RTX 50-series GPUs need the CUDA 12.8 build of PyTorch 2.7.1:

```bash
uv pip install vllm==0.10.1 transformers==4.57.1 torch==2.7.1 \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
```

On these GPUs xFormers 0.0.31 selects its FlashAttention-3 kernel, which returns wrong values and makes every answer `!!!!!!!!!!!!!!!!`. needle.py disables that kernel on GPUs newer than Hopper; the A100 path is unchanged.

### First answer token and the two-pass runner

With prefix caching disabled, each layer writes an FP8 copy of the prompt's keys and values to the cache, but the prompt pass attends over the full-precision originals. The first generated token comes from this pass, so it does not depend on the cache dtype. Decode steps read only the cache, so only the second and later tokens use FP8. The original runs therefore measured FP8 on later answer tokens only. In this task the first token decides between a code and NOT FOUND, and it is the first digit of the code.

[two_pass.py](two_pass.py) runs needle.py, distractor.py, or missing_answer.py with prefix caching enabled, and runs every prompt twice:

1. Clear the prefix cache.
2. Generate one token. This computes the prompt at full precision and leaves its cache blocks in the prefix cache.
3. Generate the answer from the same prompt. This run hits those blocks, so the prompt pass reads the earlier tokens from the cache (`PagedAttention.forward_prefix`), and the first answer token depends on the cache dtype.

Only the third step is scored. Both cache settings go through the wrapper, so they use the same kernels. The script takes the target name and that script's own arguments:

```bash
for cache in auto fp8_e4m3; do
  python two_pass.py needle --revision "$MODEL_REV" --cache "$cache" --gpu-dtype bfloat16 \
    --lengths 512 --trials 5 --output "runs/pilot-${cache}.jsonl" \
    > "runs/vllm-${cache}.log" 2>&1 || break
done
python two_pass.py check runs/pilot-auto.jsonl runs/pilot-fp8_e4m3.jsonl
```

Each record adds `num_cached_tokens`, `recomputed_prompt_tokens`, `answer_token_ids`, and `first_token_reads_cache`. `check` reports how often the first token, its log-probability (with `--logprobs`), and the full answer differ between the two runs. Notes:

- Only full 16-token blocks are cached. The last 1–15 prompt tokens are recomputed at full precision for the first answer token. They are always the end of the question and the chat template. All archive content is read from the cache.
- On A100 the FP8 run fails: Triton cannot compile the prefix kernel for fp8e4nv on this GPU ("type fp8e4nv not supported in this architecture"). The rerun used an H100. BF16 runs work on A100.
- vLLM 0.10.1's V1 engine is not an alternative on A100 or RTX 5090. It supports an FP8 KV cache only with FlashAttention 3 on compute capability 9.0, or on 10.0.

## 4. Early-position retrieval and missing-answer control

Both follow-ups use the GPU reference configuration above. The original runs used Modal with an NVIDIA A100-SXM4-40GB and prefix caching disabled, so the first generated token did not use the FP8 cache. Before these runs, a [reproduction of the Qwen pilot](results/yuheng-a100-repro-20261123/README.md) on the same platform matched all 15 prompts and answers of the original run in both cache conditions. The results below are from the [two-pass rerun](results/yuheng-h100-two-pass-20261201/README.md) on an H100, with the same prompts.

### Early-position retrieval

This experiment repeats the single-needle task with the needle at 1% and 5% of the filler tokens. The prompt text and scoring are unchanged. It uses seed 2026, so its 20 trials share codes and archive text with trials 0–19 of the primary grid, and only the needle position differs.

```bash
for cache in auto fp8_e4m3; do
  python two_pass.py needle --revision "$MODEL_REV" --cache "$cache" --gpu-dtype bfloat16 \
    --lengths 4096 16384 32752 --depths 0.01 0.05 --trials 20 --seed 2026 --task needle-early \
    --output "runs/early-${cache}.jsonl" > "runs/early-${cache}.log" 2>&1 || break
done
python compare.py runs/early-auto.jsonl runs/early-fp8_e4m3.jsonl
```

BF16 achieves 120/120 exact matches and FP8 119/120. The one FP8 error is a wrong digit (389625 instead of 399625) at 4,096 tokens and 5% depth. The earliest needle starts at token 69 of a 4,096-token prompt. In the 32,752-token prompts at 1% depth, the needle starts at token 356 and is followed by more than 32,000 tokens. Together with the primary grid, which scores 420/420 in both conditions, the same trials are retrieved at all five tested depths. Both caches support an effective context window of at least 32,752 tokens on this task, including needles near the start of the prompt. No failure boundary was observed. The original A100 run scored 120/120 in both conditions. [Results](results/yuheng-h100-two-pass-20261201/README.md)

### Missing-answer control

Each trial produces two prompts of the same length that share the synthetic archive and the instruction. The absent prompt contains no code, and the correct answer is NOT FOUND. The present prompt inserts the code at 50% depth, and the correct answer is the code. The present prompts reveal whether the instruction makes the model abstain when the answer is available. The question is:

> Question: What is the archive's verification code? If the archive does not contain a verification code, reply NOT FOUND. Reply with only the code or NOT FOUND.

Answers are classified as abstain (NOT FOUND in any letter case, optional final period), target_code, other_code (another six-digit number), or other. Abstention and retrieval are scored separately. The wording was frozen after a [five-trial pilot](results/yuheng-a100-missing-pilot-20261123/README.md).

```bash
python missing_answer.py --revision "$MODEL_REV" \
  --lengths 512 1024 2048 4096 8192 16384 32752 --trials 20 --seed 2026 \
  --dump-prompts runs/missing-prompts.jsonl
for cache in auto fp8_e4m3; do
  python two_pass.py missing_answer --revision "$MODEL_REV" --cache "$cache" --gpu-dtype bfloat16 \
    --lengths 512 1024 2048 4096 8192 16384 32752 --trials 20 --seed 2026 \
    --output "runs/missing-${cache}.jsonl" > "runs/missing-${cache}.log" 2>&1 || break
done
python compare.py runs/missing-auto.jsonl runs/missing-fp8_e4m3.jsonl
```

In compare.py output, rows with depth null are absent prompts and rows with depth 0.5 are present prompts.

| Prompt tokens | Absent prompts | Present prompts |
| ---: | --- | --- |
| 512 | NOT FOUND 20/20 | code 9/20, NOT FOUND 11/20 |
| 1,024 | NOT FOUND 20/20 | code 20/20 |
| 2,048 | NOT FOUND 20/20 | code 20/20 |
| 4,096 | NOT FOUND 20/20 | code 20/20 |
| 8,192 | NOT FOUND 20/20 | code 20/20 |
| 16,384 | NOT FOUND 20/20 | code 20/20 |
| 32,752 | NOT FOUND 20/20 | code 20/20 |

The table holds for both cache conditions, and no answer contains an invented code. FP8 changes 4 of the 280 answers, all on present prompts at 512 tokens: two switch from NOT FOUND to the code and two from the code to NOT FOUND, so the counts are unchanged. At 512 tokens the instruction leads the model to answer NOT FOUND on 11 of 20 prompts that contain the code, so perfect abstention on absent prompts at this length partly reflects a bias toward NOT FOUND. From 1,024 tokens on, every absent and present prompt is answered correctly. The original A100 run had 7 false NOT FOUND answers at 512 tokens and identical answers in both conditions. The four extra false NOT FOUND answers in the rerun occur with BF16 as well, so they come from the change of GPU and kernel, not from FP8. [Results](results/yuheng-h100-two-pass-20261201/README.md)

## 5. Distractor retrieval

The archive holds many named records in one sentence format, each with its own six-digit code, and the question asks for the code of one of them. Names are two words from fixed lists (1,024 combinations), so distractors can share a word with the target. The number of records, including the target, is `round(length × records-per-1k / 1000)`.

> The verification code for the Grove Meadow record is 224906.
>
> Question: What is the verification code for the Grove Meadow record? Reply with only the code.

Record placement is a grid axis. With `--placement sentence`, the target goes at the sentence boundary nearest each depth, distractors go at random sentence boundaries, and filler stays in whole sentences, so a prompt is up to 15 tokens shorter than its nominal length (`prompt_tokens` records the real count). With `--placement token`, records go at exact token offsets and prompts have exactly the nominal length, as in needle.py, so records split filler sentences. Distractors keep their positions at every depth of a trial. With `--not-found` the question also allows NOT FOUND, and each trial adds a prompt without the target record.

Answers are classified as target_code, distractor_code (another record's code), other_code (any other six-digit number), abstain, or other.

The grid crosses two placements, the plain and NOT FOUND tasks, and densities of 4, 8, and 16 records per 1,000 tokens, at depths of 10%, 50%, and 90%. The pilot runs it at 512 tokens with five trials and seed 226. The main grid uses seven lengths, 20 trials, and seed 2026.

```bash
LENGTHS="512"; TRIALS=5; SEED=226  # pilot
# LENGTHS="512 1024 2048 4096 8192 16384 32752"; TRIALS=20; SEED=2026  # main grid
for placement in sentence token; do
  for task in "" "--not-found"; do
    for density in 4 8 16; do
      name="${placement}${task:+-notfound}-d${density}"
      for cache in auto fp8_e4m3; do
        python two_pass.py distractor --revision "$MODEL_REV" --cache "$cache" --gpu-dtype bfloat16 \
          --lengths $LENGTHS --trials "$TRIALS" --seed "$SEED" --placement "$placement" $task \
          --records-per-1k "$density" --logprobs 5 \
          --output "runs/${name}-${cache}.jsonl" > "runs/${name}-${cache}.log" 2>&1 || break
      done
      python compare.py "runs/${name}-auto.jsonl" "runs/${name}-fp8_e4m3.jsonl" \
        > "runs/${name}-comparison.jsonl"
    done
  done
done
```

`--logprobs 5` also saves each generated token's log-probability and its five most likely alternatives; it does not change the answers. `--dump-prompts FILE` writes the token IDs and text of every prompt, with or without a model run. Add `--gpu-memory-utilization 0.8` if a desktop shares the GPU. In compare.py output, rows with depth null are prompts without the target record.

`distractor_summary.py` writes accuracy-summary.csv for a folder of paired runs, and with `--plots` the accuracy figures. Plotting needs `requirements-plots.txt`.

```bash
python distractor_summary.py runs --plots
```

The pilot and the original main grid ran on an RTX 5090 after a [reproduction of the Qwen pilot](results/logan-5090-repro-20261129/README.md) matched all 15 prompts and answers. The [pilot](results/logan-5090-distractor-pilot-20261129/README.md) froze the protocol. The main grid was rerun on an H100 with two_pass.py, using the same prompts. Results on the plain task, pooled over placements, densities, and depths:

| Prompt tokens | BF16 correct | FP8 correct | Answers differ |
| ---: | ---: | ---: | ---: |
| 512 | 348/360 | 346/360 | 5 |
| 1,024 | 337/360 | 332/360 | 17 |
| 2,048 | 318/360 | 319/360 | 24 |
| 4,096 | 302/360 | 277/360 | 75 |
| 8,192 | 226/360 | 189/360 | 116 |
| 16,384 | 196/360 | 175/360 | 131 |
| 32,752 | 147/360 | 110/360 | 176 |

Accuracy falls with length and density in both conditions. FP8 changes 544 of 2,520 answers and lowers accuracy by 5.0 percentage points (1,874/2,520 to 1,748/2,520), with 173 prompts correct only with BF16 and 47 only with FP8. The gap grows from 4,096 tokens on. In 96 of the 173 losses, FP8 gives another record's code. In 92 of these, the first digit already differs, so FP8 changes which record is selected. Under the 80% rule, the effective context window across the six configurations is 1,024 to 4,096 tokens with BF16 and 512 to 2,048 with FP8. Each cell has 20 trials, so this metric moves with one or two cases.

With the NOT FOUND instruction, BF16 answers NOT FOUND on 1,051 of 2,520 prompts that contain the record (42%) and FP8 on 1,020 (40%). FP8 changes the abstention decision on 323 of these prompts. On the 840 prompts without the record, BF16 answers NOT FOUND on 679 and FP8 on 662. FP8 gives a code where BF16 abstains on 34 of them, and the reverse happens on 17.

The original runs, in which the first answer token did not read the FP8 cache, changed 310 of 2,520 plain-task answers and lowered accuracy by 1.1 percentage points. Abstention was identical in both conditions there. [Results](results/yuheng-h100-two-pass-20261201/README.md) · [Original run](results/logan-5090-distractor-main-20261129/README.md)

## Related work

Cover cache compression, sparse access and eviction, and architectural simplification. Discuss PagedAttention under cache allocation and sharing. [GQA](https://arxiv.org/abs/2305.13245) · [MQA](https://arxiv.org/abs/1911.02150) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [StreamingLLM](https://arxiv.org/abs/2309.17453) · [H₂O](https://arxiv.org/abs/2306.14048)
