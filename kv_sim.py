"""Simulated low-bit KV cache for the vLLM retrieval experiments.

vLLM 0.10.1 stores the KV cache only in the model dtype or in FP8. This wrapper keeps the native
BF16 cache, but rounds a copy of every key and value to a low-bit grid and writes that copy, so
attention reads the values a real low-bit cache would return. The keys and values the layer is
currently attending over are left untouched. It measures the accuracy effect only: the cache still
occupies BF16 memory.

Quantization: asymmetric round-to-nearest, separately for every token and KV head, in groups of
--group-size channels of the head dimension. Each group's scale and minimum are rounded to FP16,
as a real cache would store them. Keys are quantized after RoPE, as vLLM writes them.

Every prompt goes through two_pass.py, so the first answer token reads the cache as in the FP8
rerun. The wrapper sets --cache auto itself and labels the records with cache "int<bits>_sim":
  python kv_sim.py --bits 4 --group-size 32 needle --revision REV --lengths 512 --output out.jsonl
Requires the V0 engine with the XFormers backend, which two_pass.py selects by default.
"""
import argparse
import importlib
import sys

import two_pass


def fake_quantize(x, bits, group_size):
    """Round x to `bits` bits in groups along the last dimension and return a new tensor in x's dtype."""
    import torch

    *lead, dim = x.shape
    if dim % group_size:
        raise ValueError(f"Group size {group_size} does not divide the head dimension {dim}.")
    levels = 2 ** bits - 1
    groups = x.float().reshape(*lead, dim // group_size, group_size)
    low = groups.amin(-1, keepdim=True).half().float()
    scale = ((groups.amax(-1, keepdim=True) - low) / levels).half().float()
    # A constant group has zero range; any positive scale reproduces it exactly.
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    codes = ((groups - low) / scale).round().clamp(0, levels)
    return (codes * scale + low).reshape(x.shape).to(x.dtype)


def install(bits, group_size):
    """Make vLLM write quantized copies of keys and values to the paged cache. Returns a counter of
    the key rows written (tokens summed over layers), so callers can check the patch is in use."""
    from vllm.attention.ops.paged_attn import PagedAttention

    original = PagedAttention.write_to_paged_cache
    stats = {"rows": 0}

    def write(key, value, *args, **kwargs):
        stats["rows"] += key.shape[0]
        original(fake_quantize(key, bits, group_size), fake_quantize(value, bits, group_size),
                 *args, **kwargs)

    PagedAttention.write_to_paged_cache = staticmethod(write)
    return stats


def simulated_runner(bits, group_size):
    label = f"int{bits}_sim"

    def runner(args):
        if args.cache != "auto":
            raise ValueError("The simulated cache is built on the native cache (auto).")
        stats = install(bits, group_size)
        run, metadata = two_pass.vllm_runner(args)
        # The target script writes args.cache into every record; label them with the simulated format.
        args.cache = label

        def scored(ids):
            before = stats["rows"]
            answer, memory = run(ids)
            written = stats["rows"] - before
            if written < len(ids):
                raise RuntimeError(f"Only {written} key rows went through the quantizer for a "
                                   f"{len(ids)}-token prompt; the patch did not reach the model.")
            # Rows summed over layers, warm-up and scored run.
            return answer, {**memory, "kv_sim_rows_written": written}

        return scored, {
            **metadata, "scale_policy": f"simulated {label}: per token and KV head, FP16 scale and minimum",
            "kv_sim_bits": bits, "kv_sim_group_size": group_size,
        }

    return runner


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bits", type=int, choices=range(2, 9), default=4)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("target", choices=two_pass.TARGETS)
    parser.add_argument("target_args", nargs=argparse.REMAINDER,
                        help="The target script's own arguments, without --cache")
    args = parser.parse_args()
    if args.group_size < 1:
        parser.error("--group-size must be positive")
    if any(arg == "--cache" or arg.startswith("--cache=") for arg in args.target_args):
        parser.error("kv_sim.py sets --cache auto itself; leave it out")
    module = importlib.import_module(args.target)
    # Each target's main() looks up vllm_runner in its own module namespace at call time.
    module.vllm_runner = simulated_runner(args.bits, args.group_size)
    sys.argv = [f"{args.target}.py", *args.target_args, "--cache", "auto"]
    module.main()


if __name__ == "__main__":
    main()
