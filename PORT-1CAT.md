# Qwen4-35B-A3B on the V100 host · 1Cat technique trials

## Baseline and acceptance

2026-12-14 06:30 UTC. Started from clean 8d87588f9 on port-1cat.
The reference checkout is 1CatAI/1Cat-vLLM 40acfd4 (v1.6.0 README).
Use independent implementations in Strata. The machine is a single PCIe V100 32 GB.
The v1.4 pack's native_experts.txt contains 40 rows, all type 12/12
(Q4_K gate, up and down), 1,769,472 bytes per expert. The MTP pack is IQ4_NL.
Q6_K support stays compiled in. This run cannot establish a speed win for Q6_K experts.

Build and test files live in ./cfg. Run build.sh base on the original
source. It uses private CMake 3.31.10 (system 3.25 failed the CUDA20 check),
CUDA 12.8 with sm_70, q4_lite, Release, portable, native and Q6K experts,
nice 19, two jobs and CUDA_VISIBLE_DEVICES empty. Keep the executable separately
before rebuilding. Model paths and switches come from strata-v100-unbound14-fast.json.
Use loopback port 8099, private logs, home and working directory.
Benchmark with bench.py, recording results.jsonl.
Prioritize story. Require a gain above roughly 3% noise and identical prompt
and greedy output IDs on five 256-token requests and one 13k+ input.
The shared GPU request marker is set. The first grant check was closed.

## Source review before the trace

* 1Cat's skinny_moe_qpn_sm70.cu tiles a TP-sharded W2 with K=128.
  Here K=512 on one card. iq_kernels.cu already runs gate/up, SiLU product and
  Q8_1 quantization in native_gu_fused_kernel. Test changing work per warp
  independently of the Q4_K scale and minimum arithmetic.
* fp8_qpn8_sm70.cu uses contiguous vector reads and K=128 groups.
  The large native Q8_0 dense layers in index.txt have K=2048 or 4096.
  Strata can copy the original codes and scales into aligned planes. Its
  existing packed kernel loops over rows and does all reductions in one warp.
  Trial Q will unroll the loads and share reductions across the four warps.
* qsa_prompt_attn.cu already keeps float acc[2][2][8] in the Volta MMA
  loop. Head width here is 256. The D=128 shared-output round trip removed
  by 1Cat is absent. Strata also has device-resident expert planning, CUDA
  graphs for verifier windows and grouped prompt outputs without atomics.
* verify_kernels.cu uses one warp per token for top-8 plus a plan merge.
  Its GDN state dot has four ordered 32-element partials. A warp port must
  keep that order and the speculative commit boundary.
