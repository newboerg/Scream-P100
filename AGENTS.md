# Qwen4 q4e multi-P100 fork

Upstream base is Megla123/Scream-P100 commit 317079b. Preserve the two-card CLI, profile JSON, GGUF row format, and arithmetic. The new option applies to the Qwen4 q4e engine.

## Operation

Build with CUDA 12.x for sm_60 using `bash engine-q4e/build.sh`. With a fresh data directory, use `bash setup.sh DATA --model qwen4_35b --cards 5`, followed by `bash run.sh DATA`. For specific physical GPUs, add e.g. `--gpu 2,0,1,3,4` to setup. Setup keeps existing profiles. For a direct engine invocation, set CUDA_VISIBLE_DEVICES in the intended order and add `--cards 5` to the usual q4e arguments. The count includes the first two devices. The default is two. Other Scream engines retain their upstream device layouts.

## Hardware and placement

The PCIe Tesla P100 16 GB has 732 GB/s of local HBM2 bandwidth and a 250 W maximum board power according to [NVIDIA's datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-p100/pdf/nvidia-tesla-p100-PCIe-datasheet.pdf). Local HBM bandwidth does not predict cross-socket traffic. The development host reports Gen3 x16 and a SYS path between its two cards on separate NUMA nodes. Check the target topology with `nvidia-smi topo -m`.

Devices 0 and 1 retain q4e's tensor split, graphs and KV allocations. Devices 2 through N-1 hold disjoint contiguous ranges of the quantized PLE embedding table. Each helper gathers the requested rows locally. Only the selected row bytes pass through pinned host buffers. No helper-to-helper peer access is needed. This reduces host memory used for the private PLE copy. Additional cards do not increase the two main cards' KV capacity or distribute their attention and expert kernels.

Assign whole rows by quotient and remainder. Shard sizes differ by at most one row. Each helper keeps a 256 MiB VRAM margin at allocation time. If its range exceeds the remaining budget, look up the tail directly in the mapped GGUF. The Q4_K_XL table examined has 160,003,584 rows of 72 bytes (10.73 GiB). Q6_K uses 136 bytes per row (20.27 GiB), so a 16 GB helper needs the host fallback with three cards total. Each shard reserves staging for all 16 requested heads, including the case where every lookup lands on one shard. The host restores head order and uses the upstream dequantizer. The helper streams are synchronized before their results are consumed. Each token incurs transfers and synchronization. Speedup has not been demonstrated.

## Validation

Build on the GPU host. For a RAM build set B and TMPDIR to an executable tmpfs with several GiB available and copy the linked binary back to persistent storage. The development build uses CUDA 12.8 and GCC 13.

Run the lookup regression with:
```sh
nvcc -arch=sm_60 -std=c++17 engine-q4e/bench/ple_shards_test.cu engine-q4e/src/gguf_min.cpp -o /tmp/q4e-ple-test
/tmp/q4e-ple-test
```
Pass a Qwen4 GGUF first shard as an optional argument to compare actual encoded rows at the first and last device-resident rows and at both host-tail boundaries. This passed on IQ4_NL (Q4_K_XL) and Q8_0 (Q6_K) PLE tables for each shard count.

The synthetic test uses 97 rows, checks all rows byte for byte, and places one through four logical shards on the available physical devices. On the two-P100 development host all four layouts passed with fully resident rows and with a seven-row residency limit to force mixed host/device lookups. Profiles for counts 2 through 6 were generated. The default profile matched upstream byte for byte. Explicit GPU order is retained in the multi-card profile. Hardware acceptance on 3, 4, 5 and 6 physical P100s remains open. On each target compare greedy tokens and dumped logits against the two-card build on the same GGUF, then compare prompt and decode rates, peak memory, temperature and power at the same context length.

## Full engine comparison

On an idle host with enough free VRAM, run the following from the repository root. Set MAX_CARDS to the number of visible cards (2 through 6). Use the same CUDA toolkit and build options for the upstream 317079b executable and the fork. The output directory must be new.

```sh
bash engine-q4e/bench/compare_cards.sh "$UPSTREAM_Q4E" engine-q4e/build/q4e "$FIRST_GGUF" "$MAX_CARDS" "$OUTPUT_DIR"
```

The script compares the full next-token logits and 16 greedy token IDs per prompt against upstream. It exercises both single-step input (4 tokens) and chunked prefill (257 tokens) with an 8192-position context. It stops at the first mismatch and preserves dumps and logs.

On 2026-12-22, the CUDA 12.8 build of 3de8180 on two PCIe P100s produced byte-identical dumps with the default CLI and explicit --cards 2 on Qwen4 UD-Q4_K_XL. Requests for 3 through 6 cards exited with code 2 on this host. Compute Sanitizer memcheck reported zero errors for the separate synthetic and GGUF boundary tests. These checks do not establish parity with upstream or throughput on additional physical cards.
