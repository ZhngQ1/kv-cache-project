"""Run needle.py, distractor.py or missing_answer.py so the first generated token reads the KV cache.

With the reference vLLM setup (V0, XFormers, no prefix caching, no chunked prefill), the prompt pass
attends over the full-precision keys and values and only writes the FP8 copy to the cache. The first
generated token is sampled from that pass, so it never sees the FP8 cache; only later tokens do.

This wrapper turns on prefix caching and runs every prompt twice:
  1. clear the prefix cache, so no earlier prompt can be reused;
  2. warm-up: generate one token, which computes the whole prompt at full precision and leaves
     its cache blocks (FP8 under fp8_e4m3) in the prefix cache;
  3. scored run: the same prompt hits those blocks, so vLLM recomputes only the uncached tail
     (at most one block) and its attention reads every earlier token from the cache
     (PagedAttention.forward_prefix). The first generated token now depends on the cache dtype.
Only the scored run is recorded. Run both cache settings through this wrapper so they share the
same attention kernels.

Usage, with the target script's own arguments unchanged:
  python two_pass.py needle --revision REV --cache fp8_e4m3 --output out.jsonl ...
  python two_pass.py distractor ...
  python two_pass.py missing_answer ...
Check that the fix took effect on a finished pair of runs:
  python two_pass.py check BASELINE.jsonl QUANTIZED.jsonl
"""
import importlib
import json
import os
from pathlib import Path
import sys

TARGETS = ("needle", "distractor", "missing_answer")


def vllm_runner(args):
    """Same engine settings as needle.vllm_runner, plus prefix caching and the two-pass run."""
    os.environ.setdefault("VLLM_USE_V1", "0")
    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "XFORMERS")
    from importlib.metadata import version
    import torch
    from vllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        raise RuntimeError("FP8 experiment requires a launch-tested CUDA or ROCm GPU backend.")
    if torch.version.cuda and torch.cuda.get_device_capability() > (9, 0):
        # xFormers picks its Hopper-only FlashAttention-3 kernel on newer GPUs, where it returns wrong values.
        from xformers.ops.fmha import dispatch
        dispatch._set_use_fa3(False)
    from needle import GEN_TOKENS

    fp8 = args.cache == "fp8_e4m3"
    engine = LLM(
        model=args.model, revision=args.revision, dtype=args.gpu_dtype,
        kv_cache_dtype=args.cache, calculate_kv_scales=fp8, enforce_eager=True,
        max_model_len=max(args.lengths) + GEN_TOKENS, max_num_seqs=1,
        enable_prefix_caching=True,
        gpu_memory_utilization=getattr(args, "gpu_memory_utilization", 0.9),
    )
    block_size = engine.llm_engine.cache_config.block_size
    logprobs = getattr(args, "logprobs", None)
    warmup = SamplingParams(temperature=0, max_tokens=1)
    params = SamplingParams(temperature=0, max_tokens=GEN_TOKENS, seed=args.seed, logprobs=logprobs)

    def generate(ids, sampling):
        result = engine.generate([{"prompt_token_ids": ids}], sampling, use_tqdm=False)[0]
        assert result.prompt_token_ids == ids
        return result

    def run(ids):
        if not engine.reset_prefix_cache():
            raise RuntimeError("vLLM could not clear the prefix cache.")
        if generate(ids, warmup).num_cached_tokens:
            raise RuntimeError("Warm-up reused cached blocks; the prompt pass was not full precision.")
        result = generate(ids, params)
        cached = result.num_cached_tokens or 0
        # Only the last, possibly partial, block may be recomputed; everything before it is read
        # from the cache.
        if cached < len(ids) - block_size:
            raise RuntimeError(f"Scored run reused only {cached} of {len(ids)} prompt tokens.")
        output = result.outputs[0]
        memory = {
            "num_cached_tokens": cached,
            "recomputed_prompt_tokens": len(ids) - cached,
            "answer_token_ids": list(output.token_ids),
        }
        if logprobs is not None:
            # Same layout as needle.py: per generated token, [token ID, text, log-probability] of
            # the chosen token and the top alternatives, most likely first.
            memory["answer_logprobs"] = [
                [
                    [token_id, entry.decoded_token, round(entry.logprob, 6)]
                    for token_id, entry in sorted(step.items(), key=lambda item: -item[1].logprob)
                ]
                for step in output.logprobs
            ]
        return output.text, memory

    return run, {
        "backend": "vllm", "vllm": version("vllm"), "torch": torch.__version__,
        "device": "rocm" if torch.version.hip else "cuda", "gpu": torch.cuda.get_device_name(),
        "cuda_version": torch.version.cuda, "hip_version": torch.version.hip,
        "weight_dtype": args.gpu_dtype, "calculate_kv_scales": fp8,
        "scale_policy": "dynamic" if fp8 else "native",
        "first_token_reads_cache": True, "prefix_caching": True, "block_size": block_size,
    }


def check(baseline_path, quantized_path):
    """Report how often the first token, its log-probability and the full answer differ between two
    paired runs. If the first token reads the cache, its log-probability should differ in almost
    every case even when the token itself is the same; in the old one-pass runs it never differs."""
    load = lambda path: [json.loads(line) for line in Path(path).read_text().splitlines()]
    baseline, quantized = load(baseline_path), load(quantized_path)
    if len(baseline) != len(quantized):
        raise ValueError("Runs have different numbers of cases.")
    first = logprob = full = 0
    has_logprobs = all("answer_logprobs" in row for row in baseline + quantized)
    for before, after in zip(baseline, quantized):
        if before["prompt_sha256"] != after["prompt_sha256"]:
            raise ValueError("Runs are not in the same case order.")
        first += before["answer_token_ids"][:1] != after["answer_token_ids"][:1]
        if has_logprobs:
            logprob += before["answer_logprobs"][0][0] != after["answer_logprobs"][0][0]
        full += before["answer"] != after["answer"]
    modes = {row.get("first_token_reads_cache", False) for row in baseline + quantized}
    print(f"two-pass runs: {sorted(modes)}")
    print(f"{len(baseline)} paired cases: first token differs in {first}, answer differs in {full}")
    if has_logprobs:
        print(f"first-token log-probability differs in {logprob}")
    else:
        print("no saved log-probabilities; rerun with --logprobs for the stronger check")


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "check":
        check(sys.argv[2], sys.argv[3])
        return
    if len(sys.argv) < 2 or sys.argv[1] not in TARGETS:
        sys.exit(f"usage: python two_pass.py {{{','.join(TARGETS)}}} ARGS... | check BASELINE QUANTIZED")
    target = sys.argv[1]
    if any(cache in sys.argv for cache in ("fp32", "int8")):
        sys.exit("two_pass.py only applies to the vLLM cache settings (auto, fp8_e4m3).")
    module = importlib.import_module(target)
    # Each target's main() looks up vllm_runner in its own module namespace at call time.
    module.vllm_runner = vllm_runner
    sys.argv = [f"{target}.py", *sys.argv[2:]]
    module.main()


if __name__ == "__main__":
    main()
