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

## Validation

Build in progress. No GPU measurements yet.
