# Qwen4 q4e on 2–6 PCIe P100s

Upstream is Megla123/Scream-P100 at 317079b. Preserve the two-card CLI, profile, GGUF layout and arithmetic. Other Scream engines retain their upstream device layouts. This branch supersedes the earlier helper-only PLE experiment.

## Running

Build on the GPU host with CUDA 12.x for sm_60. LOKI uses CUDA 12.8 and GCC 13. For a RAM build set B and TMPDIR to an executable tmpfs with several GiB available, then copy the linked binary to engine-q4e/build/q4e. Use a fresh data directory because setup preserves existing profiles.

```sh
bash engine-q4e/build.sh
bash setup.sh DATA --model qwen4_35b --quant q6_k --cards 3
bash run.sh DATA
```

For Q8_0 select `--quant q8_0` with at least three 16 GiB boards. Setup uses the same pinned Unsloth revision for Q4, Q6 and Q8 and checks model file sizes and hashes. The Q8_0 files occupy about 60 GB combined. The first shard alone is about 38.2 GB. Full-model Q8 remains experimental.

For explicit physical ordering add e.g. `--gpu 2,0,1`. Otherwise setup selects the least busy P100s and groups them by NUMA node. Verify the topology with `nvidia-smi topo -m`. For direct engine execution set CUDA_VISIBLE_DEVICES in the intended order and pass the card count to q4e. The [PCIe P100 data sheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-p100/pdf/nvidia-tesla-p100-PCIe-datasheet.pdf) specifies up to 250 W per board. Verify cooling and power protection for the full card count before sustained tests. LOKI's current protection was designed for up to three GPUs.

## Architecture and limits

Without a flag or with `--cards 2`, q4e uses the original two-way tensor split. For tests only, Q4E_LAYER_SPLIT=1 selects the layer path even on two boards. Three to six boards automatically use the layer path. The earlier PLE shard benchmark is separate from the inference engine. The token and PLE tables stay in host RAM, with the original mapped option Q4E_TABLES_RAM=0.

Each GPU owns a consecutive range of the 40 layers. The planner uses actual free VRAM minus 512 MiB per device and prefix sums of GGUF tensor sizes, KV and pooled key estimates, including the final output projection on the last card. It rounds to whole layers. Repacking, duplicated tensors and CUDA workspace make the estimate approximate. Startup checks for 256 MiB remaining per device after graph creation. A failed allocation or reserve check requires a smaller context or more free VRAM. There is no automatic spill of full layers.

Each stage runs both tensor halves locally on a shared main stream with q4e's auxiliary streams. They share the normalization, PLE and residual update. A local addition replaces the inter-card reduction. Residual and normalization data cross each boundary via pinned host memory, with no peer access requirement. K/V and pooled keys stay local to the attention layer. Raw QSA index keys use upstream's mapped host storage.

For more than 32 new tokens, the layer reader processes all but the last token in blocks. Each stage can work on a different block. CUDA events order transfers between stages and guard reuse of the pinned host buffers. Ring depth equals the stage count. Q4E_LAYER_CHUNK defaults to 1024 and accepts 128 through 4096. The engine halves the block size to leave an estimated 320 MiB free, falling back to windows if 128 rows do not fit. Q4E_PF=0 forces windows. Single-token decode still traverses stages sequentially.

The layer path supports one text conversation. A partial rewind replays the prompt. Tiered KV, vision and batch slots remain specific to the default two-card engine. Layer profiles initially request 262144 positions for Q6 and 131072 for Q8. These are configuration values. Check actual free memory before increasing context.

For optional speculative decoding pass `--spec 2 --lookup 7` to q4e in serve mode. The final stage holds the MTP layer and draft vocabulary. The main model verifies up to eight rows and commits the accepted prefix. Use `--spec 0 --lookup 0` for direct throughput comparisons. MTP requires a compatible model and additional memory. Leave it disabled for Q8 until tested.

## Validation

On an idle host, set MAX_CARDS to the number of visible P100s and OUTPUT_DIR to a new directory. Use identical CUDA toolchains and a Q4 or Q6 first shard. Upstream has no Q8_0 expert path for the full comparison.

```sh
bash engine-q4e/bench/compare_cards.sh "$UPSTREAM_Q4E" engine-q4e/build/q4e "$FIRST_GGUF" "$MAX_CARDS" "$OUTPUT_DIR"
```

For the 8192-position Q6 dump test on two 16 GiB cards set Q4E_KV_KEEP_MIB=700 and Q4E_PF_CHUNK=256 for the reference and fork. The 32768-position serve profile uses different settings. The script compares all 248320 next-token float logits and 16 greedy IDs after 4, 257, 33, 1025, 2057 and 4097 input tokens at 8192 context. The first comparison uses the original defaults. Check the fallback against upstream separately with Q4E_PF=0 and Q4E_WIN=8. Different reader kernels can produce different logits.

To test generation, continuation and rewind with greedy decoding and seeded sampling, capture stdout from each command and compare token arrays. Inspect stderr for acceptance statistics.

```sh
Q4E_LAYER_SPLIT=1 python3 engine-q4e/bench/layer_serve.py engine-q4e/build/q4e "$FIRST_GGUF" --spec 0 --lookup 0 > plain.jsonl
Q4E_LAYER_SPLIT=1 python3 engine-q4e/bench/layer_serve.py engine-q4e/build/q4e "$FIRST_GGUF" --spec 2 --lookup 7 > drafts.jsonl
cmp plain.jsonl drafts.jsonl
```

For Q8_0, extract the first eight experts from each of blk.0.ffn_down_exps.weight, blk.0.ffn_gate_exps.weight and blk.0.ffn_up_exps.weight (8912896 bytes each). Pass the three raw slices in that order.

```sh
nvcc -arch=sm_60 -O3 -std=c++17 engine-q4e/bench/layer_q8_test.cu -o /tmp/layer-q8
compute-sanitizer --tool memcheck --error-exitcode 19 /tmp/layer-q8 DOWN GATE UP
```

On LOKI the Q8_0 kernel comparison against CPU dot products gave maximum absolute errors below 9e-7 on both halves. Memcheck found zero errors. This checks selected real weights only. Full inference on 3, 4, 5 and 6 physical P100s remains open.

## Earlier window-only measurements at 793d92f, 2026-12-22

Two Tesla P100 PCIe 16 GB on separate sockets, SYS interconnect, CUDA 12.8 sm_60. Built upstream 317079b from a git archive and the fork in separate RAM builds. With UD-Q4_K_XL and UD-Q6_K, default and explicit `--cards 2` matched upstream byte for byte for both prompts and both token files per quant. The forced layer path separately matched the upstream window reference on both models. In the 257-token Q4 case the default bulk reader and windows gave different first IDs (197 and 220 respectively). This is reproducible with upstream alone.

| Model | GPU 0 layers | GPU 1 layers | Free MiB after layer graphs at 8192 |
| --- | --- | --- | --- |
| UD-Q4_K_XL | 0–21 | 22–39 | 2925 / 3443 |
| UD-Q6_K | 0–20 | 21–39 | 1261 / 1175 |

With equal free VRAM on three boards, the GGUF metadata and planner predict Q6 boundaries 0/15/28/40 at 262144 positions and Q8_0 boundaries 0/14/27/40 at 131072 positions. Largest estimated stage sizes are 10.65 GiB and 12.62 GiB respectively before additional buffers and repacking. Validate allocations, accuracy and thermals on physical boards before increasing context.

The Q4 text server test sent three GEN requests with 4, 2057 and 4 tokens in one process, greedy 16 each. Both the forced layer path and upstream with bulk prefill disabled returned identical IDs across the QSA threshold and the subsequent rewind. For the middle request the layer path read 179.0 tokens/s and generated 61.4 tokens/s. Upstream read 354.6 tokens/s and generated 116.6 tokens/s. These are single-run protocol timings on two GPUs, including the effect of different window sizes. Leave the original engine enabled for two GPUs.

For a separate Q4 regression build on LOKI, logical stage d selected CUDA device d modulo 2. Each physical board's estimated capacity was divided by the number of stages assigned to it. Only this test binary relaxed the visible-device count check. Three, four, five and six stages matched the upstream window dumps byte for byte for both prompts. This exercises the residual transfers, layer boundaries and local KV placement. It cannot test addressing physical devices 2–5, their PCIe topology or aggregate VRAM. The release executable rejects requests for more visible GPUs than are available.

The same test build also matched the Q6 window reference with three logical stages (11, 20 and 9 layers) on two physical boards at 8192 context.

## Pipelined prefill on LOKI, 2026-12-22

Two physical P100s, the same CUDA build settings and quant files as above. The default engine, explicit `--cards 2` and forced layer engine each matched upstream 317079b byte for byte on all six lengths for both models. The separate test build also matched upstream with three through six logical stages on Q4 and three on Q6. The release executable returned exit status 2 when asked for three cards on this host. Q4 generated identical tokens for eight serve requests across greedy and seeded sampling, continuation and rewind with and without drafts.

Median of three warm requests with 2048 input and 128 output tokens, 8192 context, one slot, greedy, no drafts. The earlier reference runs used 793d92f in original two-card mode, Strata 0.2.34 with automatic layer placement and llama.cpp 3f4c934b9 with equal layer split. Strata converted some weights and llama.cpp used HTTP. All runs used the same input IDs. Each cell gives prefill tokens/s, decode tokens/s and total seconds.

| Quant | Original two-card mode | New layer mode on two cards | Strata | llama.cpp |
| --- | --- | --- | --- | --- |
| Q4 | 1940.7 / 108.7 / 2.233 | 1453.2 / 69.5 / 3.239 | 693.3 / 56.4 / 5.212 | 648.6 / 45.1 / 6.021 |
| Q6 | 848.3 / 109.5 / 3.582 | 1438.6 / 69.6 / 3.250 | 657.4 / 55.2 / 5.417 | 633.7 / 45.2 / 6.093 |

With 256 input tokens and 128 output tokens, original Q6 took 1.388 s and the new layer mode took 2.027 s. Keep the two-card default, especially for long replies. With MTP and lookup enabled the new layer mode took 1.804 s and 3.266 s on the short and long Q6 cases. Its prefill block fell from 1024 to 512 for memory. All 776 Q6 benchmark tokens matched with and without drafts, as did Q4. Leave layer drafting opt-in. The original engine and this fork in two-card mode also matched all 776 Q4 tokens with drafts enabled, at 2.082 s and 2.083 s for the long case.

The fallback with Q4E_PF=0 also matched the original eight-row window reference for 4 and 257 input tokens on Q4 and Q6. The maximum temperatures sampled every five seconds throughout these short tests were 47 and 46 °C. Repeat thermal testing under sustained load on the target hardware.

## Two-card Q6 profile correction

Rebuild q4e and generate fresh profiles. For an existing two-card Q6 profile with one slot, 32768 positions and speculation off, set `Q4E_SKIP_UNUSED_MTP=1`, `Q4E_KV_KEEP_MIB=700` and `Q4E_PF_CHUNK=1024` in the profile environment. Existing profiles are preserved by setup. The switch only affects the native two-card serve path with speculation disabled. Explicit `--spec 2` still loads the draft layer. The defaults for direct invocation, dumps and the layer pipeline are unchanged.

The old Q6 profile failed at startup on two 16 GiB P100s at 32768 positions. With unused NextN weights and KV omitted, the new profile retained 523 MB free when serving. A 256 / 32640 / 256 input sequence with 64 greedy output tokens per request matched all 192 upstream IDs. The middle prompt took 17.717 s to read versus 34.484 s with upstream 317079b at 256 rows and Q4E_KV_KEEP_MIB=460 (152 MB free). This compares complete configurations. The improvement includes larger prefill blocks. Do not use the tight reference reserve as a deployment default.

The earlier 3.582 s Q6 two-card result used a 256-row block. In a repeat at 8192 positions the same executable at 256, 512 and 768 rows took 3.577, 2.832 and 2.598 s respectively for 2048 input and 128 output tokens. Keep tensor split on two cards even for this prompt-heavy workload. Layer mode remains the option for three through six cards.

With the corrected profile at 8192 positions the median was 2.308 s (1805.0 input and 108.9 output tokens/s). At 32768 positions it was 2.304 s. All 776 generated IDs matched the earlier Q6 benchmark in each case. Q4 with explicit MTP and lookup still matched the 776 upstream IDs and took 2.082 s.
