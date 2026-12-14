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
