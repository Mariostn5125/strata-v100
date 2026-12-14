# Qwen4-35B-A3B DFlash2 on the V100 host

Base commit `68d642db5`. Test machine is a single Tesla V100-PCIE-32GB, CUDA 12.8, sm_70.
The target is the Unbound 40-layer GGUF/pack used by the production configuration. All runs use private copies.

## Recommended the V100 host configuration

Use `./cfg/best.json` on 127.0.0.1 port 8098. It matches the tested
`dfbest` configuration except for its log filename. Use the Q4_0 selector pack with
`--draft dflash2 --draft-tap block-input --draft-fallback none --spec 8 --draft-conf 0.35`
and the English draft vocabulary. The service and its configuration are unchanged.
The GGUF engine is `build-v100/strata`. Auto continues to select MTP.

### Final Release binary

MTP uses `--spec 3` with the production MTP weights. The comparison uses four MTP calls
per workload (`mtp3d`, `mtp3e`) and six DFlash2 calls (`dfv8c35c`, `dfbest`, `dfv8c35d`).
Means are arithmetic averages of the reported decode rates. Acceptance is the sum accepted
divided by the sum offered, with suffix drafts removed.

| Workload | MTP tok/s | DFlash2 tok/s | Change | MTP acceptance | DFlash2 acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | 164.0 | 183.3 | +11.8% | 1248/1578 (79.1%) | 2105/3459 (60.9%) |
| story | 114.2 | 118.5 | +3.7% | 874/2228 (39.2%) | 1235/2433 (50.8%) |
| think | 164.9 | 218.8 | +32.7% | 1195/1490 (80.2%) | 2328/3261 (71.4%) |

### Including the earlier tuned builds

These are all ten calls per workload for each setting. The two additional tuned DFlash2
runs used the same attention and GEMM changes before specializing convolution. The MTP
controls include all five server starts. No runs were excluded based on speed or I/O.

| Workload | MTP tok/s | DFlash2 tok/s | Change | MTP acceptance | DFlash2 acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | 163.3 | 182.2 | +11.6% | 3065/3920 (78.2%) | 3529/5714 (61.8%) |
| story | 115.3 | 120.6 | +4.6% | 2197/5562 (39.5%) | 2054/4039 (50.9%) |
| think | 167.7 | 221.7 | +32.2% | 2996/3690 (81.2%) | 3874/5394 (71.8%) |

### Interpretation

- Width 8 includes the anchor and up to seven proposals. At confidence 0.35 it gave the best
  balance across these English workloads. Confidence 0.50 raised acceptance by offering fewer
  tokens, without a corresponding speed improvement. A higher acceptance fraction alone does
  not imply faster decoding. For example, MTP accepts more of its proposals on code but offers
  fewer tokens per round.
- The largest gain was on the train problem. The benchmark calls this case think and disables
  reasoning tags. It is not a measurement of long, open-ended reasoning. Story acceptance was
  about 51%, well above the earlier llama.cpp observation on different text. The small story
  speed difference is within run-to-run variation.
- The BF16 selector was competitive in a low-I/O run. The Q4 selector saves about 174 MiB,
  and greedy GPU time differed by less than 0.5%. The English draft vocabulary is a workload
  choice. The target still verifies against the full vocabulary.
- Storage traffic varied substantially despite all 10,240 experts fitting on the GPU. The final
  three Q4 runs read 1,668, 155 and 3,734 MB across their decode requests. The two untuned
  DFlash2 controls on the final binary averaged 190.3 / 119.5 / 218.5 tok/s on code, story and
  think. These sampled runs do not establish an end-to-end speedup over untuned DFlash2.
  On the same deterministic draft traces, GPU time dropped from about 1.51 to 1.21 ms/round,
  a 20% reduction. The verifier still accounts for most of the round.
- The supplied historical production ranges were lower than some of the new MTP runs.
  All reported percentage changes use the new controls. These results cover a single
  V100-PCIE-32GB, English prompts and the Unbound target on the V100 host.

## Exact greedy output

Temperature zero, five prompts, 256 output tokens each. The final Release binary matched
**1,280/1,280 raw token IDs** in all three tests. The plain reference had zero drafts.
The columns give accepted / offered draft tokens. Only the launch test includes suffix lookup.

| Prompt | IDs matched | Q4, deterministic | Q4, launch settings | BF16, deterministic |
| --- | ---: | ---: | ---: | ---: |
| code | 256/256 | 144/232 (62.1%) | 144/236 (61.0%) | 145/229 (63.3%) |
| story | 256/256 | 106/208 (51.0%) | 106/209 (50.7%) | 105/206 (51.0%) |
| think | 256/256 | 202/254 (79.5%) | 202/259 (78.0%) | 200/267 (74.9%) |
| sql | 256/256 | 111/205 (54.1%) | 112/211 (53.1%) | 113/209 (54.1%) |
| science | 256/256 | 128/218 (58.7%) | 128/218 (58.7%) | 129/226 (57.1%) |

The deterministic comparisons disable suffix lookup, lookup chains and cache reuse.
The launch test uses normal scheduling and cache settings, enabling lookup on the draft side.
The fresh undrafted run, the initial reference and the reference with normal scheduling agreed.
Width 6 and 7 also matched the original reference in the first sweep at confidence 0.35.

On the deterministic prompts the two selectors took 584 rounds at 1.2070 GPU ms/round
for Q4 and 583 at 1.2015 for BF16. Their proposals can differ. The final Q4 run reproduced
the original Q4 drafter’s proposals and confidence scores at the logged precision of four
decimal places across all 584 rounds. The checks cover these prompts and this target.

## Preparation

Packed the supplied RadixArk checkpoint with `terminal/tools/dflash2_pack.py` using
`--q4_0`, then `--convert-selector`. Both files in `$MODELS/dflash2-pack` have 81 tensors
and match the Qwen4 pins in `terminal/strata_control/drafting.py`.

| Selector | MB | SHA-256 |
| --- | ---: | --- |
| BF16 | 405.4 | 0396fbc9a0569ec33e3890408491ccb1dc7e5c2fc5e771a58763293beed21d29 |
| Q4_0 | 222.7 | 5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b |

The checkpoint has five GQA layers, 16 query heads, two KV heads, head size 128 and width eight.
Use `--draft-tap block-input` for layers following 19, 23, 27, 31 and 35.

## Build and dispatch

System CMake 3.25.1 failed to select CUDA C++20. Used CMake 4.5.1 and Ninja with GCC 12.

```sh
export PATH=/usr/local/cuda-12.8/bin:$VENV/bin:$PATH
nice -n 19 cmake -S engine -B build-v100 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=70
nice -n 19 cmake --build build-v100 --target strata -j2
```

Source inspection shows that `strata` already dispatches to FP32 tiled attention with ordinary loads,
FP32 K/V and integer dot products on sm_70. Its BF16 and INT8 MMA paths require sm_80 and are
guarded at compile time and dispatch. Keeping the FP32 path avoids FP16 conversion of the ring.
The Qwen4 Control gate and the separate .strata loader require sm_75 in the base revision.

The standalone CUDA 12 build also linked successfully. The loader and the optional device profile
now admit Volta. On sm_70 the standalone drafter calls the same tiled FP32 attention and planar Q8
merge as the GGUF engine, using the existing allocation of 17 chunks × 8 rows × 16 heads × 130 floats.
Later devices keep their original dispatch. No standalone inference has been measured.

```sh
nice -n 19 cmake -S engine/src/q4lite -B build-lite-v100 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DQ4LITE_CUDA_ARCH=70
nice -n 19 cmake --build build-lite-v100 --target strata-q4-lite -j2
```

## Validation

The `strata` Release build completed with `q4_lite` geometry, sm_70 only and eight verify
rows. All CUDA dependencies resolve. Control recognized the actual GGUF binary with a
supplied sm_70 architecture. The attention-mode and causal-mask host test passed.

The broader drafting tests had 445 passes, two skips and one import error under Python 3.11.
The failing split-engine test passed separately with a nested string quote in
`tests/split/test_split_engine.py:739` changed in memory only for Python 3.11 compatibility.
The pack/vocabulary tests had 13 passes and one skip.

The sm_70-only production `dflash2.cu` object built. CUDA 12.8 `cuobjdump -sass` shows
DP4A instructions and no HMMA, IMMA, LDGSTS or LDSM. The production implementation therefore
needs no PTX replacement. Control now permits sm_70 for an explicit DFlash2 launch.
All seven tests in `test_drafting_qwen4.py` passed, including the new V100 GGUF server arguments.
Auto remains MTP.

`terminal/tools/dflash2_greedy.py` compares the raw `T` IDs from the persistent engine.
It checks each response length and proposal counters and rejects a baseline that drafted.
The comparison passed a synthetic protocol check and caught one deliberately changed ID at index 195.
The five prompts tokenize to 40, 48, 97, 36 and 35 input tokens respectively.

## the V100 host procedure

Use the guarded runner `bash ./cfg/fair.sh` for the private runs. Each starts under
`flock /run/gpu.lock` with an open window and an empty compute-process query.
The supervisor watches for the window closing and cleans up its own child PIDs.
No service changes. Logs, configs and token IDs stay in that private directory.
The options below describe completed runs. For new sampled runs use fresh labels and
matching JSON and log filenames to preserve the mapping to the JSONL records.

- `greedy/plain greedy/df6c35` runs deterministic, temperature-zero checks with no lookup,
  no checkpoint reuse, no MTP and 256 output tokens each. The server requires `--spec 2`
  even in the plain config. The tested path supplies `--draft-fallback none`.
- `bench/mtp3 bench/df6c35` starts the two servers sequentially on loopback port 8098.
  Use the production target settings, including int8 KV, 32K context, 8192 prefill and mmap experts.
  The selected vocabulary is `terminal/data/draft_vocab_en.bin` (40,525 entries) for the English suite.
  Config names encode the maximum verify width and confidence in hundredths, e.g. `df6c35` is
  `--spec 6 --draft-conf 0.35`. The table names the selector and vocabulary exceptions.
- This is the requested `bench.py` suite. It uses two sampled calls per workload,
  512 tokens maximum, temperature 0.6, top-p 0.95 and top-k 20. The train problem is named
  `think` but the script disables thinking tags for every workload. The greedy train prompt opens
  the thinking tag. The speed and equality checks answer different questions.

The private server uses a separate home and log directory and sets
`STRATA_KEEP_LEFTOVERS=1` and `STRATA_OOMD_ROOM=0`. Results are in
`results.jsonl`. Each label has an engine log with suffix counters.

## Volta tuning

The original short-context attention benchmark passed `ctx + 5000` to a 2,048-key sliding
window. Every requested length therefore used all 2,047 context keys. The revised benchmark uses
the requested context, retains wraparound coverage at full length and accepts `q4lite` for causal
16:2 GQA. The GEMM tool accepts `cols=N` and checks nonuniform weight codes. The CPU-reference
parity test now also covers the Qwen4 projections and widths 1–8.

The first sweep used the original GPU kernels. Three optimizations were tested separately.

- Center each packed Q4 byte before the integer dot product. Adding 120 to 0–15 stays within a byte.
  Toggling bit 7 then represents −8 through 7 in two's complement. An exhaustive CPU check
  passed all 65,536 packed four-byte combinations. This avoids summing each activation column for
  the zero point. For variant 17, static IDP.4A instructions fell from 288 to 192.
- Reduce across eight activation columns per warp while preserving the original shuffle order.
- Split 32 attention queries per block into 16 or 8 with the same 128-key chunks and FP32 accumulation.
  CUDA 12.8 reports 210 registers/thread and 43,040 shared bytes for 32 queries, 168 and 32,288
  for 16, and 168 and 26,912 for 8. These figures describe resource usage only.

The signed Q4 table selects variants 46 (small), 47 (gate + up) and 48 (remaining Qwen4
matrices) by shape. All 240 CPU parity cases passed and 328 comparisons at each of 3 and 8
output columns matched the reference bitwise. The microbenchmark estimate for all projections
combined dropped from 668 to about 450 µs per round. Set `STRATA_DF2_SM70=0` to disable
the new Volta defaults. Manual GEMM overrides remain available.

At width 8 and confidence 0.35 the 16-query and 8-query prototypes matched the baseline's
seven proposals and reported confidences (four decimals) at all 584 greedy anchors.
Both also matched the undrafted 1,280 target tokens. The measured GPU time for the drafter
fell from 1.5121 ms/round to 1.2579 and 1.2345 respectively. At 2,047 context keys the
8-query kernel took 87.2 µs versus 66.1 µs before tuning and 55.0 µs for 16 queries.

### Integrated attention and GEMM

Keep 128 threads and 16 queries per block on sm_70 for causal 16:2 GQA with 2,064 ring slots.
The fixed ring modulus and grouping allow constant folding. Each query keeps the same arithmetic
and order. At all nine lengths the quantized output and FP32 scale bytes matched the original
kernel. The larger 256-thread block cost extra time at short lengths. Increasing the unroll factor
from four to eight or 32 saved less than 1 µs in the best cases.

| Context keys | Original µs | Volta µs |
| ---: | ---: | ---: |
| 0 | 23.3 | 15.6 |
| 47 | 39.6 | 23.1 |
| 128 | 62.5 | 34.3 |
| 255 | 61.3 | 33.5 |
| 503 | 61.2 | 46.0 |
| 512 | 61.5 | 46.1 |
| 768 | 62.1 | 46.6 |
| 1,024 | 62.2 | 46.7 |
| 2,047 with wrap | 65.2 | 49.7 |

The integrated kernels took 1.2244 GPU ms/round (1.2469 wall) at width 8, about 19% below
the original drafter. All 584 greedy proposal lists and logged confidence values again matched
the original, as did all 1,280 target tokens versus plain. The CPU-reference GEMM tests passed
240/240. The synthetic DFlash2 CUDA graph tests passed for 16:2 and 32:8 heads with eight
captures, eight replays and a rebuild each. The Qwen4 graph hash remained `87d0dd7e7f986e6f`.
Both engine binaries linked with the optimized kernels.

### Further optimizations

The Qwen4 convolution stride is 512 with 2,048 channels and groups of 16. Specializing these
dimensions lets the compiler fold integer divisions and bounds checks. Median times over three
runs of 2,000 calls fell from 2.75 to 2.53 µs for convolution plus quantization and from 6.19
to 5.26 µs for the residual, RMS and quantization kernel. The output hashes matched.
The linked Release binary with the specialized kernels took 1.2070 GPU ms/round (1.2294 wall)
and retained all 584 draft traces and 1,280 undrafted output IDs. With the new kernel
defaults disabled in the same attention/GEMM build, the drafter took 1.5163 GPU ms/round.

Other experiments did not justify changes. Disabling the forked streams took 1.2368 ms
and the alternate head took 1.2228 ms, compared with 1.2244 ms before convolution tuning.
A four-column specialization for short accepted prefixes passed 240 CPU cases, but slowed
the context projection at three columns from 28.0 to 30.9 µs. Including that change took
1.2107 ms/round versus 1.2048 for the convolution prototype alone.

## Sampled decode by server run

Each workload cell shows mean generated tok/s and the pooled drafter acceptance rate.
The log’s suffix lookup counters are subtracted before pooling. OS read MB sums the
storage reads reported by the engine across the six workload requests, excluding warm-up
and long prefill. The benchmark asks for `cache_prompt=false`. Logs still show partial
prompt reuse on the second request. No measurements were discarded.

DFlash2 settings give maximum verify width / draft confidence. The selector is Q4 unless
marked BF16. The broad vocabulary has 106,299 entries, compared to 40,525 for English.
The benchmark requests no fixed seed for the two calls per case. Small speed differences can reflect the generated
text or storage traffic. The raw per-request results are in `results.jsonl`.

### Original kernels

| Run | Setting | Code | Story | Think | OS read MB |
| --- | --- | ---: | ---: | ---: | ---: |
| mtp3 | MTP 3 | 168.2 · 77.7% | 119.2 · 38.2% | 179.6 · 85.2% | 12 |
| df6c35 | DFlash2 6 / 0.35 | 182.0 · 63.6% | 122.9 · 52.1% | 202.7 · 72.8% | 627 |
| df4c35 | DFlash2 4 / 0.35 | 176.8 · 69.4% | 122.9 · 50.3% | 205.1 · 80.4% | 121 |
| df8c35 | DFlash2 8 / 0.35 | 197.4 · 63.3% | 120.0 · 45.8% | 224.8 · 71.0% | 13 |
| df5c35 | DFlash2 5 / 0.35 | 185.4 · 66.9% | 127.2 · 49.4% | 200.7 · 71.8% | 2 |
| df7c35 | DFlash2 7 / 0.35 | 191.8 · 62.6% | 126.0 · 49.4% | 227.1 · 72.4% | 0 |
| df6c50 | DFlash2 6 / 0.5 | 193.1 · 73.0% | 123.3 · 63.2% | 223.2 · 76.5% | 0 |
| df6c20 | DFlash2 6 / 0.2 | 182.9 · 54.0% | 124.3 · 36.4% | 224.6 · 69.4% | 0 |
| df6c35bf | DFlash2 6 / 0.35 BF16 | 200.6 · 66.5% | 122.0 · 47.1% | 218.1 · 74.9% | 0 |
| df8c40 | DFlash2 8 / 0.4 | 187.1 · 61.0% | 127.6 · 58.5% | 192.6 · 72.1% | 420 |

### Signed DP4A and tiled attention

| Run | Setting | Code | Story | Think | OS read MB |
| --- | --- | ---: | ---: | ---: | ---: |
| mtp3b | MTP 3 | 154.1 · 78.1% | 106.3 · 39.0% | 156.4 · 78.3% | 1,283 |
| dfv7c35 | DFlash2 7 / 0.35 | 204.2 · 65.6% | 126.3 · 48.2% | 236.3 · 74.4% | 0 |
| dfv8c35 | DFlash2 8 / 0.35 | 211.9 · 66.8% | 132.1 · 53.4% | 233.9 · 70.4% | 43 |
| dfv8c50 | DFlash2 8 / 0.5 | 198.2 · 71.7% | 125.3 · 61.0% | 233.4 · 81.0% | 0 |
| mtp3c | MTP 3 | 166.1 · 77.0% | 122.7 · 41.8% | 172.6 · 82.4% | 0 |
| dfv7c40 | DFlash2 7 / 0.4 | 194.0 · 66.2% | 127.0 · 53.8% | 224.2 · 75.5% | 82 |
| dfv8c35bf | DFlash2 8 / 0.35 BF16 | 131.6 · 62.3% | 100.3 · 50.8% | 191.6 · 72.8% | 3,486 |
| dfv8c40 | DFlash2 8 / 0.4 | 194.9 · 65.2% | 121.8 · 51.4% | 232.1 · 72.7% | 75 |
| dfv7c50 | DFlash2 7 / 0.5 | 198.3 · 72.6% | 106.3 · 61.8% | 196.1 · 78.3% | 1,242 |
| dfv7c35bf | DFlash2 7 / 0.35 BF16 | 157.6 · 63.6% | 105.6 · 50.4% | 182.1 · 74.7% | 2,226 |
| dfv8c35b | DFlash2 8 / 0.35 | 149.4 · 59.5% | 115.5 · 48.6% | 218.3 · 74.7% | 1,370 |

### Final build

The two untuned runs set `STRATA_DF2_SM70=0` on the same binary.

| Run | Setting | Code | Story | Think | OS read MB |
| --- | --- | ---: | ---: | ---: | ---: |
| dfold8c35b | untuned DFlash2 8 / 0.35 | 190.6 · 59.9% | 124.2 · 48.8% | 232.1 · 76.8% | 187 |
| mtp3d | MTP 3 | 166.2 · 79.5% | 115.8 · 39.1% | 165.1 · 78.8% | 296 |
| dfv8c35bf2 | DFlash2 8 / 0.35 BF16 | 205.4 · 63.5% | 132.4 · 51.6% | 248.8 · 76.9% | 0 |
| dfv8c35c | DFlash2 8 / 0.35 | 166.2 · 59.3% | 112.3 · 51.9% | 193.7 · 69.5% | 1,668 |
| dfv8c25 | DFlash2 8 / 0.25 | 154.8 · 51.2% | 103.3 · 41.5% | 205.1 · 67.6% | 1,906 |
| dfbest | DFlash2 8 / 0.35 | 199.5 · 62.2% | 130.1 · 51.0% | 238.2 · 73.9% | 155 |
| dfv8c35std | DFlash2 8 / 0.35 broad | 165.9 · 60.1% | 109.2 · 48.5% | 203.2 · 68.3% | 1,295 |
| dfold8c35c | untuned DFlash2 8 / 0.35 | 190.1 · 62.0% | 114.7 · 49.4% | 205.0 · 68.9% | 708 |
| dfv8c35d | DFlash2 8 / 0.35 | 184.1 · 61.1% | 113.2 · 49.4% | 224.7 · 70.8% | 3,734 |
| mtp3e | MTP 3 | 161.8 · 78.7% | 112.7 · 39.4% | 164.8 · 81.7% | 737 |

## Follow-up on 14 December

The uniform v1.4 pack saves memory but exceeds the 0.01 mean KL reference. The
original production target gains 7.8% at 32K and 8.0% at 128K on roleplay decode with
the existing DFlash2 settings. The two measurements use different targets.

### Expert conversion in Unbound v1.4

The original v1.4 GGUF has 41 blocks including MTP. The pack's `trunk40.gguf` also splits
fused dense tensors, drops the MTP block and changes header fields. To isolate the routed
experts, the test uses the original GGUF and shared PLE shard in both arms. A private
llama.cpp loader built against the local `ead0e29` objects takes exactly the 18 Q6_K and
two Q8_0 replacements from the uniform trunk. It rejects unexpected counts, types or shapes.
An idle-priority byte comparison confirmed that the other 100 routed tensors are identical
across all 15,099,494,400 bytes per file. All 120 offsets point to the named tensors in the
pack index. Both models use CPU placement for `per_layer_token_embd`, FP16 KV, flash attention and the
same tokenizer. The original llama.cpp tree is read-only throughout.

`terminal/tools/v100_eval` prepares four inputs. Each contributes 1,280 teacher-forced
next-token distributions after 256 warm-up tokens, 5,120 positions total. Texts are prose,
original multi-turn roleplay, Python source and worked reasoning. The evaluator stores
original FP32 logits temporarily and computes full-vocabulary KL(original || uniform) in
nats with double-precision reductions. A 64-position replay of the original checks drift.

### v1.4 results on the V100 host

The 20 replacements reduce the CUDA model buffer by 1,444 MiB. The mean KL is **0.03582**,
above the proposed 0.01 cutoff. Perplexity changes by just **+0.01694 (+0.391%)** overall,
but this average hides shifts in both directions. The original replay matched all 64
argmaxes with zero KL. Each distribution covers 248,320 logits. The p99 uses inclusive
linear interpolation. Pooled perplexity exponentiates the mean token loss.

| Input | Positions | Mean KL | p99 KL | Top-1 same | Original PPL | Uniform PPL | Relative change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Published story | 1,280 | 0.00038 | 0.00541 | 99.92% | 1.01615 | 1.01618 | +0.003% |
| Station roleplay | 1,280 | 0.11440 | 1.64908 | 85.78% | 34.0671 | 33.6941 | −1.09% |
| Python | 1,280 | 0.00820 | 0.12377 | 98.05% | 2.0027 | 2.0130 | +0.51% |
| Reasoning | 1,280 | 0.02030 | 0.20093 | 93.91% | 5.0840 | 5.1945 | +2.17% |
| **Pooled** | **5,120** | **0.03582** | **0.41471** | **94.41% (4,834)** | **4.33293** | **4.34988** | **+0.391%** |

The story opening is unusually predictable. In the chat, forced user turns and delimiters
account for 62% of total roleplay KL. Restricting the comparison to assistant text still
shows substantial disagreement. The larger PPL on the assistant's words also runs counter
to the apparent improvement across the full chat. This measures sensitivity to the
conversion on fixed sequences. It does not measure preference or quality of generated replies.

| Roleplay target | Positions | Mean KL | p99 KL | Top-1 same | PPL change |
|---|---:|---:|---:|---:|---:|
| Assistant content | 910 | 0.06072 | 0.38285 | 87.03% | +1.72% |
| User content | 315 | 0.22898 | 3.08957 | 81.90% | −7.53% |
| Chat delimiters, labels and separators | 55 | 0.34638 | 5.39960 | 87.27% | −8.66% |

The raw paired rows are in `./cfg/follow/comparison.csv`. Use
`metrics.py comparison.csv` for the table or add `--split-chat ref.bin` before removing
the temporary reference logits to reproduce the breakdown.

### Check with fresh prose and unmarked dialogue

A second four-way test uses a newly written story, the station scene with the role
headers and delimiters stripped, a different Python file and the original reasoning
control. Each has 1,280 positions. The control reproduced every paired CSV row exactly.
Removing tags changes the conditioning and the token boundaries. The two versions of
the scene overlap, so the two tests are reported separately.

| Input | Mean KL | p99 KL | Top-1 same | Original PPL | Uniform PPL | Relative change |
|---|---:|---:|---:|---:|---:|---:|
| Original swimming-pool story | 0.02663 | 0.20230 | 91.64% | 7.3561 | 7.3825 | +0.36% |
| Station dialogue without chat tags | 0.03331 | 0.24838 | 90.55% | 10.9410 | 10.8626 | −0.72% |
| Python writer | 0.00536 | 0.07206 | 98.83% | 1.7614 | 1.7504 | −0.63% |
| Reasoning repeat | 0.02030 | 0.20093 | 93.91% | 5.0840 | 5.1945 | +2.17% |
| **Second test** | **0.02140** | **0.19638** | **93.73% (4,799/5,120)** | **5.18136** | **5.19639** | **+0.290%** |

The 0.01 reference is met on both Python excerpts. Fresh prose, unmarked dialogue and
reasoning all exceed it. This supports a real distribution change even away from chat
boundaries. The second test is in `follow/supp`. Both 64-position replay checks returned
zero KL. The 5.09 GB reference file was removed after verifying target IDs, losses and
argmaxes on 24 rows per run against an independent NumPy computation.

### Which tensors matter?

Four partial overlays use the same original logits and positions. Each row leaves all
other tensors unchanged. These are diagnostic llama.cpp runs. A partial overlay may
violate the gate/up matching constraint in Strata. KL contributions do not add linearly.

| Converted to Q4_K | Count | Mean KL | p99 KL | Top-1 same | PPL change |
|---|---:|---:|---:|---:|---:|
| Q8_0 only (last block up and down) | 2 | 0.00039 | 0.00458 | 99.36% | −0.13% |
| Q6_K only | 18 | 0.03544 | 0.40191 | 94.53% | +0.56% |
| Gate/up only (up in blocks 0–9, gate and up in block 39) | 12 | 0.03194 | 0.43841 | 94.94% | +0.57% |
| Down only (blocks 0–3, 7, 31, 35, 39) | 8 | 0.03019 | 0.39733 | 95.04% | −0.69% |

Both projection tests exceed 0.01 by themselves. On the assistant content alone, mean
KL is 0.05688 for gate/up and 0.05343 for down. The former raises assistant PPL by 2.52%,
the latter lowers it by 4.38%. Neither partial conversion resolves the shift.

Keeping just the two Q8_0 tensors at source precision recovers very little of the
distribution shift. For reproduction see `terminal/tools/v100_eval/README.md`. The chat
breakdown can also use `--split-chat quality-ids.json` after deleting the logits.

### Roleplay at 32K and 128K

The long English chats have 32,768 and 131,072 input tokens with 80 and 300 completed
user/assistant pairs. Their casebook history uses paragraph groups from Arthur Conan Doyle's
[The Adventures of Sherlock Holmes](https://www.gutenberg.org/ebooks/1661) and
[The Memoirs of Sherlock Holmes](https://www.gutenberg.org/ebooks/834) as collaborative prose.
Both end with the same original interactive station mystery. The two histories share
their final 30,000 prefix tokens. The test compares MTP and DFlash2 on the original
production Unbound target, keeping this experiment distinct from the v1.4 conversion check.

The long-context runner uses raw `--serve` requests. Its first branch reads the whole prompt
and checks a 256-token greedy continuation against plain. The next three use matched seeds,
temperature 0.6, top-p 0.95 and top-k 20. They request 512 tokens each with different final
clues. The checkpoint leaves 2,048 prompt tokens to reread so the DFlash2 context window
is populated. Decode speed is generated tokens divided by aggregate decode time, excluding
prefill. Per-drafter acceptance subtracts suffix counts from engine totals.

The private runner in `./cfg/follow` holds the GPU lock, requires the window
and an empty process query, and supervises child PIDs throughout each run. Offline checks
passed for the protocol at both lengths and for analytic KL and self-KL. All routed tensor
shapes, offsets and tokenizer metadata matched expectations.

### Measured roleplay decode

| Fill | Drafter | Width | Confidence | Prefill s | Accepted / offered | Acceptance | tok/s | vs MTP | Greedy match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 32K | MTP | 3 | — | 11.1 | 657 / 1,696 | 38.7% | 109.3 | — | 256/256 |
| 32K | DFlash2 | 8 | 0.35 | 11.2 | 547 / 1,106 | 49.5% | 117.8 | +7.8% | 256/256 |
| 32K | DFlash2 | 6 | 0.35 | 11.5 | 545 / 1,101 | 49.5% | 118.9 | +8.8% | 256/256 |
| 32K | DFlash2 | 4 | 0.35 | 13.7 | 550 / 1,088 | 50.6% | 118.8 | +8.7% | 256/256 |
| 32K | DFlash2 | 8 | 0.20 | 11.5 | 600 / 1,682 | 35.7% | 115.8 | +5.9% | 256/256 |
| 32K | DFlash2 | 8 | 0.50 | 11.2 | 483 / 769 | 62.8% | 115.6 | +5.7% | 256/256 |
| 128K | MTP | 3 | — | 47.1 | 657 / 1,738 | 37.8% | 100.3 | — | 256/256 |
| 128K | DFlash2 | 8 | 0.35 | 59.0 | 540 / 1,078 | 50.1% | 108.5 | +8.2% | 256/256 |
| 128K | DFlash2 | 6 | 0.35 | 47.1 | 539 / 1,078 | 50.0% | 108.5 | +8.2% | 256/256 |
| 128K | DFlash2 | 4 | 0.35 | 46.2 | 533 / 1,050 | 50.8% | 108.6 | +8.2% | 256/256 |
| 128K | DFlash2 | 8 | 0.20 | 47.2 | 594 / 1,690 | 35.1% | 106.3 | +5.9% | 256/256 |
| 128K | DFlash2 | 8 | 0.50 | 47.7 | 442 / 732 | 60.4% | 103.3 | +3.0% | 256/256 |

### Repeat, token checks and recommendation

The table shows the first run for each setting. A second 128K pair ran in reverse
order. DFlash2 8 / 0.35 reached 108.26 tok/s and MTP 3 reached 100.48 tok/s (+7.7%).
Both repeated their original acceptance counts exactly. Pooling both 128K runs by
decode time gives **108.40 vs 100.40 tok/s (+8.0%)**, with 1,080/2,156 (50.1%) accepted
by DFlash2 and 1,314/3,476 (37.8%) by MTP.

On the first 128K pair, the engine reported storage reads of 54,530 MB for DFlash2
and 45,452 MB for MTP during the cold request. On the repeat these fell to 24,230 and
24,566 MB respectively, with prefill times of 46.40 and 46.29 seconds. The initial
59-second DFlash2 prefill was not reproduced. These measurements do not establish a
prefill speedup. A cold prompt can cost much more than the decode time saved on one reply.

All 14 drafted runs including repeats matched their length's plain 256-token greedy
reference, 3,584/3,584 tokens compared across two prompts. All three sampled branches
also matched the corresponding MTP token IDs in every DFlash2 run. Each branch generated
512 tokens and reused 30,720 or 129,024 prompt tokens. Plain decode was 97.6 and 88.4
tok/s respectively on the greedy branch only. It is excluded from the sampled comparison.
The private configs, prompt hashes, generated token IDs, logs and `roleplay.metrics.json`
are under `./cfg/follow`. The decode test uses the same INT8 KV cache,
8,192-token prefill setting and automatic expert cache for both drafters. The context
limits are 33,792 and 132,096 to leave room for generation.

**Keep `--spec 8 --draft-conf 0.35` for roleplay.** At 0.35 the width sweep spans
under 1% at 32K and under 0.1% at 128K. This gives little evidence for a separate
roleplay preset. Raising confidence to 0.50 improved the fraction accepted, but at
128K it reduced accepted tokens from 540 to 442 and cost 5.2 tok/s. Lowering it to
0.20 required 612 extra proposals for 54 extra accepted tokens and also slowed down.
These are matched branches of one English scene at each length. Other writing styles
may differ. The production files and the existing short-context winner are unchanged.

## Original v1.4 mixed gate and up on Volta

Branch `mixed-gateup` starts at `dde17083c` with DFlash2. The original first GGUF
has ten Q4_K gate / Q6_K up layers (0–9) and one Q6_K gate / Q8_0 up layer (39).
The down projections in 0–3, 7, 31 and 35 are Q6_K and in 39 Q8_0. All other
routed weights are Q4_K. The earlier uniform build replaced 20 tensors.

`qwen4_split_gguf.py` produced `$MODELS/unbound14-mixed-pack/trunk40.gguf` from
the original first shard. The 1,021 tensors include the 40-block trunk after 320
dense splits. `iq_pack.py --compat-bf16` created `pack-trunk40` without a second
expert copy. The standard loader still rounds 242 dense tensors for compatibility.
The PLE table stays in the original shared second shard. No routed weight requires
conversion. All routed experts together occupy 19,633,537,024 bytes.

The v7 index adds an explicit up type between gate and down. Earlier packs retain
their existing format. The reader validates all three roles and tracks the real up
span in both mmap and assembled blobs. The CPU fallback uses separate row dots,
sharing the input quantization when possible. The final block needs both Q8_K
and Q8_0 activations. The CPU library builds with two idle-priority jobs.

### Original expert integrity

`terminal/tools/v100_eval/check_pack.py` verified the v7 role types, absolute GGUF
offsets, shapes, cumulative layer offsets, blob sizes and tokenizer metadata. It
compared all 120 routed tensors against the original first shard in 1 MiB chunks.
**19,633,537,024 of 19,633,537,024 bytes matched**. The neutral 10,240-pair profile
was regenerated with `make_profile.py` and matched the uniform pack's profile.

### Mixed kernels and dispatch

The sm_70 Release program builds in `build-v100`. The two new GEMV specializations
run one launch per grouped gate/up pair. All lanes in a block use the same role,
with that role's block geometry, row stride and multi-entry reduction. The staged
prompt kernel handles 32 gate and 32 up rows together. Its 8-entry slices use
separate warps for the two formats and retain Q4_K minimum corrections and both
Q6_K subscales. The FP16 prompt fallback interleaves rows with distinct dequantizers.
Layers with equal types keep their existing dispatch. The v7 code bypasses fused
paths that expect one type for the concatenated matrix.

Offline tests passed for the packer (38/38) and intake (41 passed, one skipped).

### GPU parity

`build-v100/mixed_gateup_parity` passed on all 11 mixed layers on the V100 host. For
one real expert per layer, the mixed call produced bit-identical gate and up
floats to the two independent homogeneous calls. The interleaved FP16 fallback
matched independent dequantization for every row. The int8 test kept each real
gate and down matrix, encoding an exactly representable up matrix in the two
formats. All 37 output rows (one full tile and five remaining entries) matched
bit for bit. These checks isolate the kernels from cross-engine numerical drift.

### Original-GGUF reference

Both llama.cpp arms load the v1.4 first shard and the shared PLE second shard. The
second arm replaces all 120 routed tensors with the corresponding tensors in the
new trunk. The private loader checks type, shape and count. We compared the first
full FP32 distributions at 69 fixed prefixes (five chat prompts and 16 lengths
from 32 to 1,024 on each of story, roleplay, Python and reasoning). All 69 ×
248,320 logits matched byte for byte. Mean, p99 and maximum KL were **zero** and
top-1 was **69/69**. The first 16 greedy tokens matched on all five chat prompts
(80/80). This isolates weight preservation with the runtime fixed. The following
cross-engine test also exercises Strata's forward pass.

### Runtime comparison with llama.cpp

These use the same 69 inputs as the overlay experiment. The direction is
KL(original llama.cpp || Strata), full vocabulary, natural log. Each row includes
the dense conversion, different kernels and KV arithmetic as well as any expert
differences. Results here cannot be attributed to expert conversion alone.

| Strata target and prompt settings | Mean KL | p99 KL | Top-1 same | Greedy prefix lengths out of 16 |
|---|---:|---:|---:|---|
| Uniform, INT8 KV and experts | 0.02168 | 0.16318 | 67/69 | 1, 12, 16, 16, 10 |
| Original mixed, INT8 KV and experts | 0.01426 | 0.17928 | 66/69 | 2, 12, 16, 16, 16 |
| Original mixed, FP16 KV | 0.01332 | 0.11151 | 67/69 | 2, 12, 16, 16, 10 |
| Original mixed, FP16 expert prefill | 0.01834 | 0.24536 | 68/69 | 2, 12, 16, 16, 16 |

The five greedy prompts are code, story, reasoning, SQL and science in that order.
With production precision, all five first tokens match. The mixed runtime diverges
from llama.cpp on the third code token and the thirteenth story token. The other
three match through 16. The mean KL on those five initial distributions is 0.00768.
On the 16 roleplay prefixes it is 0.04552. The 69-prefix cross-engine mean remains
above 0.01 despite the exact weight-preservation result. Neither FP16 change
eliminates the gap. This sample differs from the earlier 5,120-position test.

### Fused mixed decode

The mode-8 CUDA kernel stages each group's activations once, then handles the two
formats in separate warp passes before the existing SwiGLU and Q8_1 epilogue.
`STRATA_MIXED_FUSED=0` keeps the separate gate/up and epilogue calls. The initial
separate and fused builds produced identical FP32 first-position logits on all
69 probes (mean and p99 KL zero) and identical greedy IDs throughout these probes.
The five 256-token checks below use the plain separate build as the reference.

### Greedy check with DFlash2

With normal launch settings, width 8, confidence 0.35 and fallback disabled, the
separate mixed build matched all 1,280 undrafted Strata IDs at temperature zero.
The five prompts in `terminal/tools/dflash2_greedy.py` each generated 256 tokens.
After excluding suffix lookup, the drafter accepted 133/232 on code, 109/209 on
story, 200/258 on reasoning, 110/212 on SQL and 130/219 on science. These counts
are for greedy generation. The throughput test uses sampled text.

The fused build also matched 1,280/1,280 tokens and every accepted/offered count.
The two runs used the same outputs and the same draft schedule. The fused decode
rates were 0.9–1.5% higher on these individual runs.

| Greedy prompt | Matched IDs in each build | Separate tok/s | Fused tok/s |
|---|---:|---:|---:|
| Code | 256/256 | 156.0 | 158.2 |
| Story | 256/256 | 133.2 | 135.1 |
| Reasoning | 256/256 | 246.3 | 248.5 |
| SQL | 256/256 | 131.7 | 133.4 |
| Science | 256/256 | 151.2 | 153.5 |

### Mixed and uniform DFlash2 throughput on the V100 host

Each row used a fresh server on localhost port 8098 and `bench.py`.
Both packs used 32,768 context, INT8 KV, 8,192 prefill, mmap experts, RAM PLE,
no prefill borrowing, the same neutral profile and the Q4_0-selq4 draft with
the 40,525-token English head, width 8 and confidence 0.35. After warmup, each
decode cell gives the mean tok/s of two unseeded requests at temperature 0.6
and pooled draft acceptance after subtracting suffix lookup. The train problem
is the benchmark's think case with thinking disabled. The two prefill columns
give prompt tok/s for 3,274 and 13,324 tokens, respectively. Raw timings are in
`./work.jsonl`. Configs and logs are in
`./cfg/mixed/`. Labels ending in `rep` use the final binary.

| Run | Code | Story | Think | 3,274 | 13,324 |
|---|---:|---:|---:|---:|---:|
| dfuniform | 193.1 · 714/1160 (61.6%) | 134.8 · 422/838 (50.4%) | 224.5 · 778/1105 (70.4%) | 2,955 | 3,001 |
| dfmixed | 178.1 · 700/1196 (58.5%) | 126.6 · 409/842 (48.6%) | 228.1 · 798/1067 (74.8%) | 2,851 | 2,990 |
| dfuniformrep | 192.6 · 711/1083 (65.7%) | 131.4 · 438/872 (50.2%) | 219.8 · 781/1054 (74.1%) | 2,920 | 3,062 |
| dfmixedrep | 183.5 · 712/1196 (59.5%) | 132.1 · 433/839 (51.6%) | 219.1 · 782/1111 (70.4%) | 2,844 | 2,985 |

Comparing the final binary on the two packs gives **−4.7% code, +0.5% story,
−0.3% think** and −2.6% / −2.5% prefill. The mean over the six decode requests
fell 1.7%. All six requests in each run generated 512 tokens. Different sampled
completions and draft acceptance affect the timing. Two repetitions provide
little evidence for a sub-percent change. The no-loss target remains unproven,
particularly on code. VRAM after the benchmark rose from 24,342 to 25,926 MiB.
Both packs kept all 10,240 experts resident. The final mixed run reported 0.4 MB
of OS reads during the six decode requests, versus 0.5 MB for uniform.

### MTP controls

The same server test with `--spec 3` used the existing IQ4_NL MTP layer from
`$MODELS/unbound14-pack/mtp-rt-iq4nl` in both arms. Only these MTP controls
depend on that auxiliary pack. The trunk differs between the two rows of each
pair. DFlash2 uses no MTP layer.

| Run | Code | Story | Think | 3,274 | 13,324 |
|---|---:|---:|---:|---:|---:|
| mtpuniform | 170.1 · 611/818 (74.7%) | 127.1 · 443/1098 (40.3%) | 175.6 · 586/742 (79.0%) | 2,976 | 3,098 |
| mtpmixed | 163.2 · 615/810 (75.9%) | 126.2 · 478/1040 (46.0%) | 168.6 · 597/760 (78.6%) | 2,875 | 2,963 |
| mtpuniformrep | 179.9 · 626/768 (81.5%) | 129.5 · 455/1072 (42.4%) | 182.2 · 625/740 (84.5%) | 2,995 | 3,091 |
| mtpmixedrep | 167.3 · 613/818 (74.9%) | 127.7 · 456/1064 (42.9%) | 175.9 · 618/756 (81.7%) | 2,883 | 2,966 |

### Direct original-shard reference in Strata

`terminal/tools/v100_eval/direct_index.py` reconstructs a second v7 expert
index from the original first shard's directory of tensors. With that shard
mapped directly, the undrafted reference produced the exact same prompt and
output JSON as the undrafted split trunk. Both DFlash2 builds therefore match
the original routed-weight reference on **5 × 256/256** IDs. This control keeps
the same dense conversion, PLE shard and Strata arithmetic throughout.

The original-shard Strata run and the fused split-trunk run also produced
byte-identical first-position FP32 logits on all 69 inputs. Mean, p99 and
maximum KL were zero. All 69 top-1 IDs and all 80 chat continuation IDs matched.
The SHA-256 of both 69 × 248,320 float dumps is
`a52430d259ccf9a0c82a611a28b204fd2a5b88b03e9f4dc6a14b30daacff2998`.
These two within-runtime controls isolate the pack's effect. Neither implies
that switching from llama.cpp to Strata preserves the full distribution.

### Tuned launch and repeated throughput

**Use `./cfg/mixed/best.json` for the original v1.4 routed
weights on the V100 host.** This is the tested `dfmixed512.json` with its own log.
It enables `STRATA_GU_NT512=1` for 16 warps per block on supported projections.
The program default stays at 256 on Volta. DFlash2 stays at width 8 and
confidence 0.35. This config serves on loopback port 8098 and leaves the
production service unchanged.

With 512 threads, all five greedy outputs again matched the direct original
reference, **1,280/1,280 IDs**, with unchanged accepted/offered counts.
The respective rates for code, story, reasoning, SQL and science were
160.3, 136.6, 253.5, 135.3 and 155.7 tok/s. All five were 1.1–2.0% faster
than fused 256 on the same tokens.

For sampled speed, the table pools two server starts and four completions per
workload for each setting. The default rows include the final binary's `rep`
runs above plus the `256b` runs. The 512-thread runs used mixed, uniform,
uniform, mixed order (labels ending in `512` and `512b`). Each cell gives
mean generated tok/s and accepted / offered draft tokens excluding suffix
lookup. Prompt columns average the two prefill calls at each length.

| DFlash2 target and threads | Code | Story | Think | 3,274 | 13,324 |
|---|---:|---:|---:|---:|---:|
| Uniform 256 | 192.1 · 1424/2251 (63.3%) | 131.4 · 846/1705 (49.6%) | 224.5 · 1564/2129 (73.5%) | 2,942 | 3,071 |
| Mixed 256 | 180.2 · 1388/2367 (58.6%) | 131.9 · 858/1676 (51.2%) | 223.9 · 1565/2137 (73.2%) | 2,828 | 2,988 |
| Uniform 512 | 196.1 · 1429/2328 (61.4%) | 137.9 · 855/1654 (51.7%) | 224.3 · 1532/2187 (70.1%) | 2,956 | 3,096 |
| **Mixed 512** | **191.2** · 1428/2330 (61.3%) | **133.2** · 838/1686 (49.7%) | **222.2** · 1541/2134 (72.2%) | 2,847 | 2,984 |

Relative to the default uniform build, mixed 512 changed code by −0.4%, story
by +1.3% and think by −1.1%, averaging **−0.27%** across all 12 decode calls.
When **both packs use 512 threads**, mixed trails uniform by 2.5%, 3.5% and
1.0%, averaging **−2.12%**. The prefill penalty is 3.7% and 3.6% respectively.
The original experts require 8.36% more bytes than the uniform version.
The measured penalty is small, but a speed-neutral conversion cannot be claimed.

Against the mixed MTP control on the final binary (`mtpmixedrep`, default 256
threads), the chosen DFlash2 config gained **14.3% code, 4.3% story and 26.3%
think**. These compare launch choices including the thread setting. Differences
of a few percent can reflect sampling noise. The unseeded runs use different
texts and acceptance rates, and only the greedy test fixes the generated IDs.

The branch patch `./mixed-gateup.patch` applies on top of
`dflash-sm70` at `dde17083c`. The two patches are incremental. Checksums of
the temporary probe dumps, per-prefix metrics, greedy IDs and server logs
remain in the private config directory. The raw logits were removed after
verification.
