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

## the V100 host run plan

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

At 22:01 UTC on 2026-12-13 the GPU window was still closed. No CUDA run had started.
The CPU-only queue in `./cfg/sweep.py` waits for the marker before each
run and retries after a revoked window. It records progress in `./work.txt`
and `./cfg/sweep.log`. After the first greedy comparison, it writes results
below and refreshes the patch. A mismatch stops the queue for review.

The planned sweep holds confidence at 0.35 across widths 4–8, checks 0.20 and 0.50 at width 6,
and compares the BF16 selector at width 6 and 0.35. The script runs the requested benchmark
unchanged and reads suffix counts from the corresponding engine log. The private server sets
`STRATA_KEEP_LEFTOVERS=1` and `STRATA_OOMD_ROOM=0`. It uses a separate home and log directory.
The benchmark JSONL is `results.jsonl`. A launch config is conditional on
a speed win and a successful greedy check of the selected configuration.

## Kernel experiments prepared before the window

The original short-context attention benchmark passed `ctx + 5000` to a 2,048-key sliding
window. Every requested length therefore used all 2,047 context keys. The revised benchmark uses
the requested context, retains wraparound coverage at full length and accepts `q4lite` for causal
16:2 GQA. The GEMM tool accepts `cols=N` and checks nonuniform weight codes. The CPU-reference
parity test now also covers the Qwen4 projections and widths 1–8.

The original `strata` binary remains the sweep baseline. Three candidate changes are isolated
under `build-v100` pending measurement.

- Center each packed Q4 byte before the integer dot product. Adding 120 to 0–15 stays within a byte.
  Toggling bit 7 then represents −8 through 7 in two's complement. An exhaustive CPU check
  passed all 65,536 packed four-byte combinations. This avoids summing each activation column for
  the zero point. For variant 17, static IDP.4A instructions fell from 288 to 192.
- Reduce across eight activation columns per warp while preserving the original shuffle order.
- Split 32 attention queries per block into 16 or 8 with the same 128-key chunks and FP32 accumulation.
  CUDA 12.8 reports 210 registers/thread and 43,040 shared bytes for 32 queries, 168 and 32,288
  for 16, and 168 and 26,912 for 8. These figures describe resource usage only.

## GPU validation

### df6c35 greedy comparison (pass)

| Prompt | Identical prefix | Accepted / offered |
| --- | ---: | ---: |
| code | 256/256 | 141/228 |
| story | 256/256 | 104/210 |
| think | 256/256 | 193/238 |
| sql | 256/256 | 111/206 |
| science | 256/256 | 128/217 |
