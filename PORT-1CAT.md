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

## Test preparation · 06:41 UTC

The GPU grant was still closed at 06:39:40 UTC. A five-minute poll records
grant state in ./cfg/windows. Each test server uses run.sh,
which acquires the shared flock, checks the grant and the empty compute
list, and keeps the lock through teardown. guard.py supervises descendants
by PID and watches for revocation. The test home is private and
STRATA_KEEP_LEFTOVERS=1 disables the server's cleanup of other engines.

client.py uses story, code, geology, structured records, roleplay and a
523-record manifest. The model tokenizer counted 14,427 IDs for the manifest
alone. server.py records input and raw generated IDs at StrataEngine.generate,
including the first emitted token. Profiling uses separate NVTX ranges to
that first ID and from there to completion. The speed run uses the supplied
bench.py. The capture wrapper passes through its lengths without logging IDs.

Independent trials prepared for the next build, all disabled for the baseline.

| Trial | Change | Evaluation |
|---|---|---|
| Q | Q8_0 plane loads, unrolled K and a separate warp reducing each column | Pending |
| G | Adapt Strata's 8-column warp GDN to the 8-row build, streaming commit stores without q loads | Pending |
| R | Eight warps per token, 16–32 per window, local top eight then a 64-way merge using original FP32 logits | Pending |
| W13 | Compute gate/up pairs together and keep SiLU and Q8_1 in the block | Pending |
| W2 | Four 32-row tiles with coalesced stores to each entry's exclusive output | Pending |
| P | Group the 48-entry prompt tiles by expert and load Q4_K with aligned 16-byte reads | Pending |

## Build checkpoints

06:45 UTC. Baseline base.bin built at 8d87588f9 (engine tree unchanged),
104,306,760 bytes, SHA-256 c08358b57851d70fca0eadab35f4616559f89c518fa52fcd2f2aa30c7508a66d.
The best.json copy currently points at that executable. Trial sources are
f90c3fdbc (Q), 92f79a2d0 (G), f0913b499 (R), 53f7cf28a (W13 and W2
independently switched) and 05a0598c7 (P). These are experimental commits
for one build. The launch copies q8, gdn, route, w13, w2 and prompt each
activate one experiment. No 1Cat code was copied. The 06:44 poll was closed.

06:51 UTC. trial.bin linked, SHA-256
fea746920600bedf613adc44d005c1c8e4da199fb0f49e4c343d837e0b7179da.
Offline cuobjdump -res-usage in resources.txt gives these registers per
thread. Q with four columns uses 40 / 72 (K=2048 / 4096), G 95 for each
variant, R 24, W13 128, W2 70 and P 118 / 116 (gate-up / down). All these
instances have zero stack and local bytes. This checks code generation only.
The GPU grant was still closed at 06:49:43. No throughput or parity result yet.
