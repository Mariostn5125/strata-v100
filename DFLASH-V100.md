# Qwen4-35B-A3B DFlash2 on the V100 host

Base commit `68d642db5`. Test machine is a single Tesla V100-PCIE-32GB, CUDA 12.8, sm_70.
The target is the Unbound 40-layer GGUF/pack used by the production configuration. All runs use private copies.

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

Use `./cfg/run.sh` for the private runs. Each starts under
`flock /run/gpu.lock` with an open window and an empty compute-process query.
The supervisor watches for the window closing and cleans up its own child PIDs.
No service changes. Logs, configs and token IDs stay in that private directory.

- `greedy/plain greedy/df6c35` runs deterministic, temperature-zero checks with no lookup,
  no checkpoint reuse, no MTP and 256 output tokens each. The server requires `--spec 2`
  even in the plain config. The tested path supplies `--draft-fallback none`.
- `bench/mtp3 bench/df6c35` starts the two servers sequentially on loopback port 8098.
  Use the production target settings, including int8 KV, 32K context, 8192 prefill and mmap experts.
  The selected vocabulary is `terminal/data/draft_vocab_en.bin` (40,525 entries) for the English suite.
  Config names encode the maximum verify width and confidence in hundredths, e.g. `df6c35` is
  `--spec 6 --draft-conf 0.35`. The usual selector is Q4_0. The `bf` suffix selects BF16.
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

## GPU validation

### df6c35 greedy comparison (pass)

| Prompt | Identical prefix | Accepted / offered |
| --- | ---: | ---: |
| code | 256/256 | 141/228 |
| story | 256/256 | 104/210 |
| think | 256/256 | 193/238 |
| sql | 256/256 | 111/206 |
| science | 256/256 | 128/217 |

### df6profile greedy comparison (pass)

| Prompt | Identical prefix | Accepted / offered |
| --- | ---: | ---: |
| code | 256/256 | 141/228 |
| story | 256/256 | 104/210 |
| think | 256/256 | 193/238 |
| sql | 256/256 | 111/206 |
| science | 256/256 | 128/217 |

### df7c35 greedy comparison (pass)

| Prompt | Identical prefix | Accepted / offered |
| --- | ---: | ---: |
| code | 256/256 | 143/228 |
| story | 256/256 | 106/206 |
| think | 256/256 | 199/248 |
| sql | 256/256 | 111/208 |
| science | 256/256 | 128/218 |

### df8base greedy comparison (pass)

| Prompt | Identical prefix | Accepted / offered |
| --- | ---: | ---: |
| code | 256/256 | 144/232 |
| story | 256/256 | 106/208 |
| think | 256/256 | 202/254 |
| sql | 256/256 | 111/205 |
| science | 256/256 | 128/218 |

## Sampled decode on the V100 host

Each cell gives mean decode tok/s, then accepted / offered across both calls and the pooled acceptance rate. Includes suffix lookup. The JSONL retains both repeats and the separate prefill tests.

| Run | Code | Story | Think |
| --- | ---: | ---: | ---: |
| mtp3 | 168.2 · 623/806 (77.3%) | 119.2 · 450/1151 (39.1%) | 179.6 · 650/764 (85.1%) |
| df6c35 | 182.0 · 693/1093 (63.4%) | 122.9 · 438/835 (52.5%) | 202.7 · 731/1012 (72.2%) |
| df4c35 | 176.8 · 629/911 (69.0%) | 122.9 · 391/774 (50.5%) | 205.1 · 693/867 (79.9%) |
| df8c35 | 197.4 · 714/1132 (63.1%) | 120.0 · 381/832 (45.8%) | 224.8 · 762/1080 (70.6%) |
| df5c35 | 185.4 · 664/998 (66.5%) | 127.2 · 414/819 (50.5%) | 200.7 · 701/995 (70.5%) |
| df7c35 | 191.8 · 697/1121 (62.2%) | 126.0 · 409/813 (50.3%) | 227.1 · 763/1059 (72.0%) |
| df6c50 | 193.1 · 674/937 (71.9%) | 123.3 · 362/571 (63.4%) | 223.2 · 741/966 (76.7%) |
| df6c20 | 182.9 · 691/1288 (53.6%) | 124.3 · 449/1218 (36.9%) | 224.6 · 759/1098 (69.1%) |
| df6c35bf | 200.6 · 710/1075 (66.0%) | 122.0 · 388/813 (47.7%) | 218.1 · 734/987 (74.4%) |

## Drafter acceptance excluding suffix lookup

Subtracting the engine’s suffix counters from each request isolates the named drafter. Repeats show the spread in sampled decode speed.

| Run | Workload | tok/s by repeat | Output IDs | Accepted / offered | Acceptance |
| --- | --- | ---: | ---: | ---: | ---: |
| mtp3 | code | 166.0, 170.5 | 1024 | 606/780 | 77.7% |
| mtp3 | story | 116.7, 121.6 | 1024 | 432/1130 | 38.2% |
| mtp3 | think | 182.6, 176.5 | 1024 | 600/704 | 85.2% |
| df6c35 | code | 195.7, 168.3 | 1024 | 684/1076 | 63.6% |
| df6c35 | story | 122.8, 123.0 | 1024 | 425/816 | 52.1% |
| df6c35 | think | 208.0, 197.4 | 1024 | 725/996 | 72.8% |
| df4c35 | code | 173.0, 180.7 | 1024 | 625/901 | 69.4% |
| df4c35 | story | 124.8, 121.0 | 1024 | 377/749 | 50.3% |
| df4c35 | think | 203.6, 206.6 | 1024 | 686/853 | 80.4% |
| df8c35 | code | 194.9, 200.0 | 1024 | 713/1127 | 63.3% |
| df8c35 | story | 121.3, 118.7 | 1024 | 373/815 | 45.8% |
| df8c35 | think | 215.6, 234.0 | 1024 | 758/1068 | 71.0% |
| df5c35 | code | 181.1, 189.8 | 1024 | 657/982 | 66.9% |
| df5c35 | story | 129.9, 124.4 | 1024 | 394/798 | 49.4% |
| df5c35 | think | 203.0, 198.4 | 1024 | 693/965 | 71.8% |
| df7c35 | code | 195.5, 188.2 | 1024 | 688/1099 | 62.6% |
| df7c35 | story | 126.0, 126.0 | 1024 | 395/799 | 49.4% |
| df7c35 | think | 225.3, 228.8 | 1024 | 762/1052 | 72.4% |
| df6c50 | code | 202.2, 184.1 | 1024 | 658/901 | 73.0% |
| df6c50 | story | 120.7, 125.9 | 1024 | 350/554 | 63.2% |
| df6c50 | think | 230.0, 216.5 | 1024 | 724/946 | 76.5% |
| df6c20 | code | 181.8, 183.9 | 1024 | 688/1275 | 54.0% |
| df6c20 | story | 124.8, 123.9 | 1024 | 439/1205 | 36.4% |
| df6c20 | think | 221.7, 227.4 | 1024 | 758/1093 | 69.4% |
| df6c35bf | code | 197.0, 204.1 | 1024 | 708/1065 | 66.5% |
| df6c35bf | story | 123.3, 120.7 | 1024 | 376/799 | 47.1% |
| df6c35bf | think | 221.1, 215.1 | 1024 | 729/973 | 74.9% |

## Comparison to MTP

- Code peaked at 200.6 tok/s with df6c35bf versus 168.2 for MTP (+19.2%).
- Story peaked at 127.2 tok/s with df5c35 versus 119.2 for MTP (+6.7%).
- Think peaked at 227.1 tok/s with df7c35 versus 179.6 for MTP (+26.5%).

These are short sampled runs. Small differences may reflect sampling noise.

The private launch file \`./cfg/best.json\` uses df7c35, the highest mean percentage change across the three workloads among DFlash2 runs. Its greedy comparison passed.
