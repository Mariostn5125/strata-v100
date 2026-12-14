# Qwen4-35B-A3B on the V100 host · 1Cat technique trials

## D and E result · 2026-12-14

**Keep adaptive MTP with confidence-based stopping for the RP config.**
Use ./cfg/best.json on the V100 host. This runs stopping.bin,
STRATA_V70_PREFILL=1, STRATA_V70_ROLL=1 and --spec 6, with the original
suffix defaults. The opt-in path applies to single-GPU, serial sm_70
MTP serving. The engine defaults remain unchanged. release.json and
release.bin reproduce the d4806a67e fixed --spec 3 control.

| Decode, tokens/s | Fixed 3 | Adaptive 1–5 drafts | Change |
|---|---:|---:|---:|
| Story, sampled |129.47|132.86|+2.62%|
| Code, sampled |178.19|181.79|+2.02%|
| Think, sampled |180.34|187.22|**+3.81%**|
| Story, greedy |129.96|134.84|**+3.75%**|
| Code, greedy |175.59|183.97|**+4.77%**|
| Train problem, greedy |178.65|184.35|**+3.19%**|
| Harbor (tide) |128.05|130.02|+1.54%|
| Inn |118.85|122.82|**+3.34%**|
| Railway (watch) |115.13|119.67|**+3.94%**|
| Three free-dialogue chats |120.44|124.02|+2.98%|
| Station call and response |120.50|127.67|**+5.96%**|
| All four long chats |120.45|124.92|**+3.71%**|

Eight bench.py passes per arm, two 512-token sampled runs per case per
pass. Fixed labels ref3, e_ref, e_repeat. Adaptive labels d_stop, d_stop2.
All passes included. Greedy short rates use 255 IDs after the first per
request. The long chats are synthetic because rp_real was unavailable.
Each uses 32,504 input and 256 output tokens, the largest that fit
the 32,768 config with the server margin. Rates are harmonic means,
giving each scenario equal weight. Each adaptive chat ran four times,
fixed ran six times except call (four). See the matched comparison below.

Both adaptive starts matched 8d87588f9 on **8,192/8,192 greedy output
IDs** and all corresponding inputs. Each start covered five short
requests, the 14,481-token manifest, four long chats twice each and
the train prompt twice (11 distinct inputs). This tests exact greedy
output. Sampled speed runs do not establish token equality. Sampled
story and code gains stayed within noise, as did free dialogue alone.
The combined long-chat and think gains cleared 3% on each start.
Prefill was stable at 3080.41 → 3090.00 (3,274) and 3232.07 → 3233.50
(13,324). Reported end-of-pass VRAM increased 36 MiB to 24,508 MiB.

Across adaptive requests with more than 20 draft rounds, actual lengths
1–5 occurred 3,533 / 5,367 / 2,672 / 1,573 / 342 times. The policy spends
fewer drafts on prose and uses longer runs on predictable continuations.
No extra lookup switch beat noise with fixed or adaptive MTP. See the
follow-up sections below for the two profiles, rejected ports and trials.

## Initial port at d4806a67e · 2026-12-14 10:00 UTC

**The initial port kept only the grouped Q4_K prompt change.** No kernel candidate
beat roughly 3% noise on story while preserving the greedy IDs.
That revision left the original decode implementation and defaults
in place. On the V100 host, ./cfg/release.json runs release.bin on loopback port 8099 with the
original v1.4 RAM settings plus STRATA_V70_PREFILL=1.

| bench.py mean, tokens/s | 8d87588f9 (base3) | release | Change |
|---|---:|---:|---:|
| Story |130.21|129.43|−0.60%|
| Code |174.99|178.00|+1.72%|
| Think |179.50|180.90|+0.78%|
| Prompt 3,274 |2969.28|3066.16|**+3.26%**|
| Prompt 13,324 |3081.40|3231.02|**+4.86%**|

Four reference and five release passes, two sampled generations per decode
case per pass. The reference is the fresh four-pass run on the original
binary. No passes dropped. Short prompt speeds on release ranged from
2913.3 to 3119.3, so that gain is close to the threshold. All five long
prompt speeds (3225.6–3234.5) exceeded the reference range (3074.4–3086.9).
Both runs ended at 24,470 MiB GPU memory used with all 10,240 experts resident.
The earlier trials that picked up a different launch configuration are
excluded as detailed under Configuration control.

**Greedy parity passed.** release.ids matches the original base.ids on
all six input sequences and 1,536 of 1,536 output IDs, 256 per request
including the 14,481-ID prompt. Greedy story was 128.39 → 130.05 tok/s,
roleplay 123.15 → 123.40 and all six together 143.32 → 144.02. The sampled
bench.py cases are speed measurements. They do not establish parity.

The optimization runs only on sm_70 with q4_lite, Q4_K for all three
expert matrices, 2048 × 512 geometry and the 48-entry tile. Adjacent
blocks process the same expert and gathered activation tile. Three
16-byte reads supply the Q4_K data and metadata. Unaligned pointers
use the scalar loader. The existing per-entry output ownership, SiLU,
quantization, accumulation order and final reduction remain intact.
Other types and unsupported launch layouts use the original path.

### Reproduction on the V100 host

The source is on port-1cat. The patch is relative to 8d87588f9.
The build script and run artifacts are under ./cfg.
Use the private base3.json and release.json to avoid changes to the shared
launch file. Set the shared request marker and wait for the grant
before rerunning. Use fresh labels. run.sh takes the exclusive lock,
checks the grant and compute list and tears down its own server by PID.

```bash
cd ./cfg
python3 compare.py base3 release
./run.sh repeat_base base3 exact 4
./run.sh repeat_port release exact 5
```

Raw bench.py passes are in results.jsonl.
The initial retained source is c23482332 with subsequent report commits.
The trace section and experiment log below record all trial decisions.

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
| Q | Q8_0 plane loads, unrolled K and a separate warp reducing each column | Reject |
| G | Adapt Strata's 8-column warp GDN to the 8-row build, streaming commit stores without q loads | Reject |
| R | Eight warps per token, 16–32 per window, local top eight then a 64-way merge using original FP32 logits | Reject |
| W13 | Compute gate/up pairs together and keep SiLU and Q8_1 in the block | Reject |
| W2 | Four 32-row tiles with coalesced stores to each entry's exclusive output | Below noise |
| P | Group the 48-entry prompt tiles by expert and load Q4_K with aligned 16-byte reads | Keep |

## Build checkpoints

06:45 UTC. Baseline base.bin built at 8d87588f9 (engine tree unchanged),
104,306,760 bytes, SHA-256 c08358b57851d70fca0eadab35f4616559f89c518fa52fcd2f2aa30c7508a66d.
The initial best.json copy pointed at that executable. Trial sources are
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

## Fast build profile · 07:03–07:05 UTC

Nsight Systems, graph-node tracing, base.bin, config base.json, no engine edits.
pro.nsys-rep, pro.sqlite, pro.ids, trace.py and roof.py are in the test directory.
The story had 61 input IDs and 96 generated. The range after ID 1 covers
95 tokens, 762.74 ms and 46 verifier rounds (42 three-row and four four-row).
All 52,512 GPU kernels in that interval have graph node IDs. The engine
reported 10,240 resident experts and a zero-doorbell verifier. No uncovered
decode kernel calls to capture were found. GPU times below sum kernel
durations including stream overlap and tracing overhead.

**Bandwidth convention.** Effective decimal GB/s is useful tensor bytes divided
by traced kernel nanoseconds. Compare to 900 GB/s. These are estimates of
useful bandwidth, not hardware DRAM counters. Use one weight read per
matrix per launch (Q8_0 is 34 B/32, HC branches each have 8192 × 256
weights). Count each expert once per active group. The trace has grid
capacity but no actual routing IDs, so the Q4_K range spans 8 distinct
experts to the full 24 or 32. The 92 draft IQ4_NL calls are separate.
For GDN count state reads and, for commit, writes. Small reductions and
gathers have low useful bandwidth even when shuffles or latency dominate.

| Decode family | µs/output ID | GB/s | % of 900 |
|---|---:|---:|---:|
| q8_v70 dense |1244.7|532.7|59.2|
| native_gu_fused Q4_K |773.7|236–729|26–81|
| gr_up_q8 |740.7|116.5|12.9|
| native_small_mmvq single-column head |643.8|812.8|90.3|
| gr_down_q8 |597.2|144.5|16.1|
| native_down_lds Q4_K |525.1|174–537|19–60|
| native_mmvq_multi shared projections |339.1|~194|21.5|
| q8_v70 verifier head |322.5|811.2|90.1|
| route_and_plan_256x8_m4, 3-row logits and selections |242.2|0.3|0.03|
| gdn_step_norm_multi |183.9|165.6|18.4|
| native_quantize_q8_1, FP32 in and Q8_1 out |178.2|15.1|1.7|
| attn_chunk_pre75, Q alone (1,512 queries × 16 × 256 × 4 bytes) |150.1|≥1.7|≥0.19|
| bf16_f32_mmvf_multi_aux_cta, router weights |149.9|136.0|15.1|
| gdn_ab_multi, alpha and beta weights |134.8|28.3|3.1|
| wait_flag_ge, host wait |102.3|—|—|
| gdn_step_commit_layers |89.0|684.9|76.1|

Prompt measured from dispatch to first output, 4,197 IDs, 4,192 in the
bulk pass. For the grouped kernels, 40 × 4,192 × 8 expert entries divided
by 48 bounds the tile count below, and 35,757 launched x blocks bound it
above. Attention counts only Q and output because sparse selected KV
lengths aren't in the trace. GDN counts h, gate, beta and output.
The 09:52 UTC repeat dims on base.bin logged cuBLAS arguments. gemm.py
removed two warmups and 40 scalar-output GEMVs and matched the remaining
940 GemmEx calls in correlation order. Kernel names and grids agree
between pro and dims for all 940. Use pro times and count the two FP16
inputs once plus the FP32 output once (2mk + 2kn + 4mn bytes). Omit
padding, split-K workspace and repeat reads from the useful bandwidth.

| Prompt family | µs/input ID | GB/s | % of 900 |
|---|---:|---:|---:|
| i8_kernel Q4_K gate/up |89.1|88–113|9.8–12.5|
| i8_kernel Q4_K down |43.1|91–117|10.1–13.0|
| prompt_attn_v70 |36.4|≥9|≥1|
| CUTLASS Kernel2 |25.7|165.3|18.4|
| gdn_rec_cols_pipe |25.5|≥58|≥6.4|
| volta_s884gemm_fp16_256x128 |14.6|166.3|18.5|
| gr_write_norm_rs, R read/write and 16-bit image |13.3|≥478|≥53|
| bf16_to_f16 |11.9|~566|63|
| block_scores_thread, Q index only (4,192 × 10 × 4 × 128 FP32) |10.9|≥1.87|≥0.20|
| gr_mix_r, R and gate reads |9.0|≥590|≥65.6|
| volta_s884gemm_fp16_128x128 |7.6|416.2|46.2|
| volta_s884gemm_fp16_64x64 |5.9|169.8|18.9|

Both vocabulary paths already exceed 90% by useful weights. The fast config
disables TSUM to enable q8_v70. This also dispatches the basic HC kernels.
Trial HC (e415870d2) allows the existing sm_70 split up and down reductions
independently. The warp GDN trial will affect verifier reads. The traced
batched commit already uses a different, high-throughput kernel.

## Configuration control

At 08:58 UTC I found that the source launch JSON had changed while this
job ran. base.json preserves the 06:31 copy with --ple-io ram. Later
copies picked up --ple-io direct, manual drafting, no saved draft costs,
no learned profile and a 1,200-second silence limit. The engine logs
confirm direct reads for alltrace, pwarp, clean and base2. **Exclude
those labels from all fast-path speed comparisons**, including the second
trace table below. The result file retains those measurements for audit.
The original baseline, Q, P, HC, W13, W2, G and R all logged the RAM lock.
As of 08:59, config.py clones the private base.json. The queued final and
prompt2 copies were corrected before starting their servers. No edits to
the shared config. Repeat the late measurements with the original settings.

## Throughput and ID checks

base.ids holds six temperature-zero input/output pairs. Prompt lengths are
61, 53, 56, 54, 64 and 14,481. Each produced 256 IDs. The engine read the
long prompt's 14,476 bulk tokens as two equal chunks of 7,238. The original
ID log including timing fields hashes to
0576fcba5133640dd2bb0cbc5fec17ac6967739064c5c29394e4ae76bda755bf.

07:08 UTC, two bench.py passes, one start. Each decode number averages
four 512-token sampled generations. Short prefill took 1,533 then 1,095 ms
with zero reused IDs in both. The first coincided with the HC link and
copy. Keep both data points and repeat the reference before final selection.

| Arm | Story | Code | Think | 3,274 | 13,324 | IDs |
|---|---:|---:|---:|---:|---:|---|
| base |129.70|176.30|177.93|2135.5 / 2989.1|3088.8|1,536 reference|
| Q |130.03|177.93|181.65|2930.9|3082.4|1,536/1,536|

07:11 UTC. Q packed 110 matrices at 1,275 MiB extra. Story +0.25%,
code +0.92%, think +2.09%. No gain beyond noise. Reject Q.

07:15 UTC. P matched all 1,536 IDs with identical inputs. Two bench.py passes
gave 130.90 / 176.35 / 183.35 story / code / think. Prompt 3,274 was
3056.7 and 3059.8 (mean 3058.25), 13,324 was 3191.3 and 3179.2
(mean 3185.25). Long +3.12% over base, short +2.31% over the second base
pass. Recheck against a fresh start. P changes only prefill so no decode
gain is attributed to it.

d27f60f7d adds a separate prompt GDN experiment (pwarp.json).
It pipelines the next key dot alongside the current query dot on the
same updated state, using a warp of eight columns × four ordered partials.
The input vectors are distributed over lanes and only one lane group
writes the output. The original FP32 order within each dot is preserved.

07:19 UTC. HC 131.40 / 179.15 / 184.07 decode, 2972.85 / 3087.90
prefill. All 1,536 IDs matched. Greedy generation time over all six
requests improved by 2.42% in throughput. Sampled story +1.31%. HC alone
does not clear the threshold. Compare individual HC kernel times in a
second trace before evaluating a combined decode path.

07:25 UTC. The Q4_K variants were switched independently. Both matched
all 1,536 IDs. W13 lost 3.55% on story. Reject this scheduling change.
W2 improved fixed-output throughput 1.91% and sampled story 1.1%, below
the standalone threshold. Check W2 kernel time with the other viable
changes. Fixed-output throughput uses total decode seconds over the
six prompts (first ID excluded), separate from bench.py.

| Arm | Story | Code | Think | 3,274 | 13,324 | Greedy vs base |
|---|---:|---:|---:|---:|---:|---:|
| W13 |125.10|173.75|179.20|2934.95|3094.95|−0.91%|
| W2 |131.12|175.85|184.18|2988.35|3083.85|+1.91%|
| G |128.20|174.75|179.38|2966.05|3090.65|−1.12%|

07:35 UTC. G matched 1,536 IDs but lost on both story and fixed-output
throughput. Reject G for decode. This is separate from the prompt
experiment in d27f60f7d.

07:44 UTC. R gave 126.82 / 169.68 / 176.97 decode, 2981.40 / 3086.20
prefill and −0.06% fixed-output throughput. All 1,536 IDs matched.
Reject the standalone 16/24/32-warp route. The next trace includes R and G
for diagnosis along with HC, W2, P and the pipelined prompt recurrence.

08:01 UTC. The reduced candidate at 0f744f673 compiles as combo.bin
(77cff54e8ec18947a655beed02689dae04709f0d3a656c15447fc2934fd4181a).
Removed Q, G, R and W13 from the source. The scheduled experiment uses
HC + W2 for decode and P for prefill. The older binaries remain available
to reproduce the individual trials. The grant remains open. Queued behind
the shared lock for the prompt recurrence and second profile since 07:44.

## Excluded second trace · 08:22 UTC (direct PLE)

alltrace.ids matches pro.ids on both the 96-ID story and 12-ID prompt
response. comparetrace.py compares the same NVTX boundaries. The diagnostic
binary enabled P, W2, HC, G, R and the new prompt GDN recurrence. No timing
here substitutes for the isolated bench.py runs.

| Kernel or combined stage | Before µs/ID | After µs/ID | Decision |
|---|---:|---:|---|
| Q4_K gate/up prompt |89.1|80.5|Retest P|
| Q4_K down prompt |43.1|40.6|Retest P|
| Prompt GDN |25.5|42.0|Remove the warp lookahead|
| Prompt attention |36.4|36.4|Keep existing register accumulation|
| HC decode including new mid stage |1337.9|1291.8|Test with W2|
| W2 decode |525.1|453.1|Test with HC|
| GDN verifier with separate norm and remaining unsplit calls |183.9|200.6|Remove|
| Top eight and planning |242.2|234.0|Too small end-to-end|

HC includes 576.1 down, 147.7 mid and 568.0 up. W2 matches the baseline
grid capacities at an estimated 202–623 GB/s (22–69% of 900). The combined
prompt kernels save 11.1 µs/input ID, about 3.5% of the traced kernel
total. Prompt GDN consumes that saving and more. Remove it.

08:29 UTC. pwarp alone matched the 1,536 IDs but reached 2857.00 /
2941.45 prefill, below the references. The reduced build removes pwarp.
50f5d4841 adds a scalar fallback for unaligned expert pointers, a guard
for the CUDA y-grid limit and fixes the branch around wide-window builds.
Test binaries clean.bin (before those guards) and final.bin (after) use
STRATA_V70_W2, STRATA_V70_HC and STRATA_V70_PREFILL set to 1.
final.bin SHA-256 is 28058248b2bd69018f41854734ad500019f90ddd74f7300fcfcea96db4e6c5c0.

Offline mapping.py checked 17,280 Q4_K sub-block reads, first row of
experts 0, 127 and 255 in the 120 trunk matrices, comparing scalar and
vector byte offsets. All matched. Simulated W2 writer indices for group
sizes 1–32 were unique and covered each tile. Neither replaces GPU parity.

## Controlled RAM repeats

09:03 UTC. final (P + HC + W2), four benchmark passes, matched 1,536 IDs.
Mean story / code / think was 131.00 / 179.16 / 183.72, short and long
prefill 3107.80 / 3236.28. Fixed-output throughput +2.37% over base.
Recheck against base3. The next HC experiment uses two rows per warp
in down and unrolls the independent rows in up to overlap K=128 loads.
The two grids currently have just 72 and 128 blocks for 80 SMs.

09:43 UTC. The fresh base3 run on base.bin completed four passes with
RAM locked. compare.py checks the full argument list, baseline env, RAM
lock, prompt lengths and each raw input/output vector against base.ids.
Use this reference for final comparisons. Fixed throughput is 1,530 divided
by the six summed decode durations. Sampled throughputs are arithmetic means.

| Arm | Story | Code | Think | 3,274 | 13,324 | Greedy story | Greedy roleplay | Greedy all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base3 |130.21|174.99|179.50|2969.28|3081.40|128.39|123.15|143.32|
| final |131.00|179.16|183.72|3107.80|3236.28|131.34|125.51|146.02|
| Change |+0.60%|+2.39%|+2.35%|+4.67%|+5.03%|+2.30%|+1.92%|+1.89%|

The first decode combination misses the gate. The wide build at 9013ae50d
uses 113/115 registers for down at 3/4 rows and 51/61 for up, no stack or
local bytes. It retains W2 and P for a comparison to final.

## RAM diagnostic trace and clean build

09:43 UTC. diag.nsys-rep uses the original RAM arguments and the six
diagnostic switches. Both input vectors and all 96 + 12 generated IDs
match pro. Same NVTX ranges. There are 45 verifier rounds instead of 46
and two five-row windows, so the per-call numbers use counts from each
trace. Include the five-row fallback, the HC middle reduction and GDN norm.

| Stage | pro µs/ID | diag µs/ID | pro → diag µs/call |
|---|---:|---:|---:|
| HC down + mid + up |1337.9|1231.7|17.269 → 16.251 per projection|
| Q4_K W2 |525.1|456.0|27.111 → 24.065|
| GDN verifier |183.9|178.9|12.662 → 12.591|
| Top eight and planning |242.2|233.2|12.505 → 12.307|
| Prompt Q4_K gate/up |89.1|80.5|40 layers|
| Prompt Q4_K down |43.1|40.5|40 layers|
| Prompt GDN |25.5|42.0|30 layers|
| Prompt attention |36.4|36.5|10 layers|

W2 reaches 196–610 GB/s (22–68% of 900). The grouped prompt projections
improve from 132.2 to 121.0 µs/ID, or about 3.5% of all traced prompt
kernel time. GDN lookahead costs an extra 16.5 µs/ID. Existing full
attention uses head width 256 and already holds the tensor-core prompt
accumulators in registers. Short-story decode attention used 150.1 µs
per ID including draft, about 2% of the traced GPU work. An FP16 reordering
of its FP32 products would risk parity with little headroom here.

09:45 UTC. prompt2 repeated P alone at 126.85 / 172.15 / 178.82 with
3006.75 / 3187.95 prefill, +1.26% / +3.46% vs base3 and all 1,536 IDs.
Build ef09d1f8d isolates P with the alignment and grid checks. wide and
fused are separate trials of the alternate HC configuration. fused adds
Strata's existing STRATA_QFUSE=1 to write Q8_1 at the producer.

09:51 UTC. Both repeats were exact on all six requests. pwarp2 averaged
127.80 / 176.22 / 181.85 with 2848.20 / 2944.70 prefill (−4.08% / −4.44%).
wide averaged 126.85 / 175.54 / 180.95 with 3082.03 / 3227.12 prefill.
Reject both changes. Story fell 2.58% on wide and its greedy aggregate
was up only 0.47%. Keep the original verifier arithmetic and dispatch.

cuobjdump on the initial reduced builds showed signed IMAD.WIDE in
the fallback down kernel where the stock C++ used an unsigned blockIdx.
c23482332 restores the unsigned index. The intermediate accepted.bin
is identical to prefonly.bin because the header changed after the
compiler read it and before it wrote its object. Forced a new compile
for release.bin. Use that binary for the decision.

09:51 UTC. The additional STRATA_QFUSE=1 switch on wide failed before
bench.py. All six prompts had the same input IDs and 256 outputs.
First different output offsets were 59, 48, 40, 21, 33 and 157 (zero-based,
in client.py order). Reject the combination. No causal claim about
STRATA_QFUSE when run by itself.

09:55 UTC. The intermediate accepted label (ef09d1f8d, before the
unsigned fix) matched all 1,536 IDs over six prompts and averaged
126.83 / 173.41 / 179.86 with 3117.32 / 3221.68 prefill in four passes.

release.bin SHA-256
58978ac71e1ae60112906e0ba4a96f1eca0aaff15eaef7af6ec0a5446361235e
is the fresh c23482332 build. stock.sh extracts the instruction words of
the default 48-entry Q4_K kernels via cuobjdump -sass. cmp matched all
2,368 gate/up and 1,328 down 64-bit words against base.bin. The new
opt-in kernels use 121 and 120 registers respectively with no local
memory or stack. Only sm_70 was built and run. No other GPU, HIP or
full cross-platform test suite was exercised.

## Follow-up 0 · Final decode profile, 10:03 UTC

Measured release.bin at d4806a67e, original RAM config, STRATA_V70_PREFILL=1.
dtrace.nsys-rep and finalroof.py live with the test configs. Both requests
match the original pro trace's raw input and output IDs. After the first
story ID, 95 generated tokens took 773.67 ms under tracing. All 53,607
launches had graph node IDs. This time there were 47 rounds (42 × 3, 3 × 4,
2 × 6). Include families costing at least 80 µs per output token.

Effective GB/s estimates use the same useful-bytes convention as above.
Nsight Systems measures durations, not physical DRAM transactions. Count
the routed trunk separately from IQ4_NL, and include all window widths.
Shared Q8 covers two 512 × 2048 projections and one 2048 × 512 projection.
Other Q8 uses inferred shapes from the grid and pack, so is approximate.
Attention counts Q alone (lower bound), routing counts logits and selected
ID/weight pairs, combine counts eight routed rows plus shared input and
output. These last ratios say little about the cost of synchronization.

| Final kernel family | µs/output ID | GB/s | % of 900 |
|---|---:|---:|---:|
| q8_v70_kernel dense |1207.6|537.22|59.69|
| native_gu_fused_kernel |808.2|231.09–737.52|25.68–81.95|
| gr_up_q8_kernel |769.3|114.64|12.74|
| native_small_mmvq_kernel head |643.8|812.76|90.31|
| gr_down_q8_kernel |620.5|142.14|15.79|
| native_down_lds_kernel |551.9|169.20–540.00|18.80–60.00|
| native_mmvq_multi_kernel shared |353.1|189.16|21.02|
| q8_v70_kernel head |322.4|811.54|90.17|
| route_and_plan |250.0|0.27|0.03|
| gdn_step_norm_multi_kernel |192.1|162.06|18.01|
| native_quantize_q8_1_kernel |178.6|15.85|1.76|
| bf16_f32_mmvf_multi_aux_cta_kernel |155.0|134.43|14.94|
| attn_chunk_kernel_pre75 |152.3|1.80|0.20|
| gdn_ab_multi_kernel |139.8|27.83|3.09|
| native_small_mmvq_kernel other |113.8|502.70|55.86|
| native_mmvq_multi_kernel other |98.9|361.72|40.19|
| combine |98.3|52.64|5.85|
| gdn_step_commit_layers_kernel |88.6|687.51|76.39|
| bf16_f32_mmvf_multi_kernel |84.5|153.49|17.05|

### What limited the decode trials

* Q8 K=128 packing added 1,275 MiB for +0.25% story. The two vocabulary kernels already use about 90% of the weight bandwidth ceiling.
* W13 paired rows duplicated work already fused by Strata. The 128-register kernel lost 3.55% on story.
* Four-tile W2 cut a call by 3.05 µs. At roughly 19 calls per token this saves under 1% of traced decode time.
* HC split kept an extra middle reduction. Its net saving was 1.02 µs per projection across about 76 projections per token.
* HC plus W2 gained 0.60% on story vs base3. The two per-call reductions together predict less than 2% overall.
* Wider HC used 113–115 down registers and more blocks. Overlapping the rows did not improve greedy throughput beyond +0.47% with W2.
* The 16–32-warp route still needed a merge. Total routing improved only 0.20 µs per call including fallback.
* Warp GDN needed separate normalization. Together they saved only 0.07 µs per call.
* QFUSE with wide HC failed the output gate on all six requests. Speed was not evaluated.
* No additional graph capture was needed. Attention's entire chunk stage was only 2% of this trace and the FP16 conversion would change arithmetic.

The biggest potential savings are avoiding whole draft or verify rounds
and reducing the cost of the HC projections. Low effective bandwidth
alone does not show a particular memory optimization will help.

## D and E · Controls, 10:06 UTC

No rp_real fixtures were available in the test paths. makerp.py builds
three synthetic multi-turn roleplay chats with recurring names, locations
and phrases. tide, inn and watch are harbor, family inn and railway scenes
with 504, 506 and 480 messages respectively. Each renders to 32,504 input
IDs in Strata's template, the 32,768 limit less 256 requested IDs and the
server's eight-token margin. Different histories precede each request.
rp8d uses 8d87588f9 for the raw reference, ref3 the release executable.

Strata's --spec 3 means a verifier window containing an anchor and at most
two MTP predictions. The default suffix minimum is three and occasional
lookup windows can reach 12. D uses --spec 6 to allocate up to five actual
MTP drafts. STRATA_V70_ROLL starts at two candidates. It updates a ring of
16 MTP rounds, excludes lookup rounds, and changes both production and
verification before the next step. Mode 1 uses 46/60/75/87% acceptance
thresholds and mode 2 uses 35/70/83/92%. Depth is reset per request.

10:10 UTC. rp8d matched the six original requests before establishing
the three new references (256 outputs each, no reused input). The
original executable gave 127.6 / 118.5 / 114.4 tok/s on tide / inn /
watch. Their harmonic mean was 119.92. ref3 repeated the inputs twice
with exact IDs and 128.25 / 119.15 / 115.30 tok/s. All RP numbers below
use predicted_per_second from the server with equal 256-token weights.
A second pass may reuse the 32,499-token prefix, so compare only decode.
The first pass prefills the whole chat. testroll.cpp passed checks for
warmup, saturation, eviction, empty windows and capping chain acceptance.

### E · Lookup opportunity

At the 255 positions after the first token of each greedy response,
repeats.py checks earlier trigrams with the benefit of knowing the
answer. A trigram matched somewhere in 7 / 4 / 13 positions, of which
only 2 / 1 / 7 had even one correct following token. Only watch had
correct runs of three or more (two positions). The repeated settings
and names in the history leave little to copy in fresh prose. ref3
used just one lookup window per pass on the three chats combined.

For a separate stress case, callback.py adds a 458-message railway chat
(call) at the same 32,504 input tokens. It asks for a familiar station
call and a choral response with five recurring names. Report this case
separately so it cannot hide a regression on freer dialogue. The E runs
use the same standard six requests, the three chats and call, in order.

### D · First live results, 10:14 UTC

Both the release reference and roll1 used three complete bench.py passes
and two RP passes. All 3,072 output IDs per arm matched the original
references (six standard requests and three long requests twice).

| Mode | Story | Code | Think | tide | inn | watch | RP mean | Greedy six |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ref3 |128.30|177.57|180.08|128.25|119.15|115.30|120.66|144.68|
| roll1 |128.98|181.30|189.00|127.65|121.50|115.65|121.40|143.70|

At depths 1 through 5 the sampled requests used 1069, 1059, 821, 566,
135 MTP chains. On watch it cut proposals from 285 to 227, but verifier
rounds rose from 143 to 158 on the first pass. Story +0.53%, code +2.10%,
think +4.95%, RP +0.61%. Recheck high acceptance with independent passes
and temperature-zero IDs on the train prompt.

10:17 UTC. roll2 was exact on the same 3,072 replayed output IDs. Three
bench.py passes gave 129.33 / 178.78 / 184.52. Two RP passes gave
127.45 / 118.85 / 118.15, mean 121.34. All changes vs ref3 were below
3%. Remove mode 2. The remaining mode has a device and serial-request
guard. The host window_rule_test passed, including all five depths,
the 16-round horizon and clamping of accepted suffix extensions.

10:20 UTC. The e_orig check used base.bin and generated 256 IDs for
each of the four long chats and twice for the 111-ID bench.py train
prompt at temperature zero. The fourth chat ran at 119.6 tok/s, 23 of
38 lookup drafts accepted in 10 windows. A retrospective trigram
match had a correct next token at 32 positions and a possible three-token
continuation at 22. These are counts of overlapping positions, not
disjoint tokens saved. The fixed baseline is e_ref, same release as ref3.

Independent E trials on release.bin follow the standard suffix default
of three tokens with up to 12 verifier rows. e_chain appends up to three
lookup drafts after MTP on matches of three or more, retaining the 12-row
limit. e_cons enables the V2 suffix index with consensus or a single match
of at least six. e_cap restricts lookup to eight rows, which also lets
Strata keep its sm_70 split GDN default. No speed difference on e_cap
can be attributed solely to shorter lookup windows.

D repeats use adaptive.bin, SHA-256
e4253617ac80b1888d73ab8c43ffdda8380312f0722b4d653c88f118825f8df5.
d_confirm repeats mode 1 on the reduced build. d_gate additionally tests
the existing --spec-min-p 0.30 to end a chain on low confidence.

10:24 UTC. d_confirm passed the six requests, all four long chats twice
and the train prompt twice (4,096 generated IDs). Five speed passes gave
130.20 / 179.42 / 184.36 tok/s. The original +4.95% think gain shrank to
+2.38% against ref3. Greedy train measured 179.63 tok/s vs 179.80 on
e_orig (time after the first token). Long decode was 128.10 / 121.25 /
115.75, mean 121.49, and 125.10 on call. Compare with e_ref before selection.

### E · Fixed reference and consensus, 10:29 UTC

e_ref and e_cons passed 4,096 generated IDs each, including a cold and
a repeated request per long chat. The repeated requests reused 32,499
prefix IDs. e_ref reached 127.60 / 118.45 / 114.75, mean 120.03, and
119.95 for call. e_cons reached 128.00 / 119.00 / 115.45, mean 120.59,
and 119.85 for call. On cold call, consensus improved lookup acceptance
from 23/38 to 18/22 but accepted five fewer tokens. Reject. Its sampled
story / code / think was 130.97 / 179.03 / 181.40 over two benchmark passes
vs e_ref 128.62 / 176.43 / 180.25.

10:32 UTC. d_gate passed all 4,096 IDs. Three passes gave 128.95 /
183.93 / 186.82 (+0.51% / +3.58% / +3.74% vs ref3). The long chats
gave 126.90 / 121.15 / 116.30 (121.30) and 124.05 for call. d_floor
isolates the same 0.30 probability threshold on release with --spec 3.
d_gate2 repeats the adaptive measurement. A separate d_stop trial tests
using confidence solely to decide whether to extend the MTP chain,
verifying the prediction already made before stopping. It permits up to
two drafts in low-acceptance windows, with 0.72 for extension at low
acceptance and 0.55 above it.

10:34 UTC. e_chain passed all 4,096 IDs. It reached 127.35 / 118.50 /
115.30 on the three chats, mean 120.17. call reached 120.95. On the first
pass, Strata accepted 0/3, 0/1, 2/4 and 2/4 of the chained proposals.
Four-chat speed was 120.37 vs 120.01 (+0.30%). The allowed lookup widths
were 1–5 and 12 so the requested three-token extension was subject to the
graph and cost policy. Sampled 128.25 / 173.70 / 181.12. Reject.

10:37 UTC. d_floor (fixed --spec 3, --spec-min-p 0.30) matched all
4,096 IDs. Story / code / think 129.48 / 179.95 / 180.92. RP 128.95 /
120.35 / 116.20 and 122.40 on call. No sampled or RP result beat the
pooled ref3 and e_ref control by 3% with this change alone.

10:40 UTC. e_cap passed 4,096 IDs. It reached 125.65 / 179.10 / 178.10,
long chats 127.60 / 118.65 / 114.85 and 119.80 on call. Four-chat
mean 120.05 vs 120.01 (+0.03%). Reject. No E trial beat noise. Keep
the original Strata suffix settings with MTP.

10:54 UTC. The independent d_gate2 run passed 4,096 IDs and gave
129.18 / 183.62 / 185.26 in five passes. Across both adaptive + cutoff
starts (eight passes total), 129.09 / 183.74 / 185.84, long RP
126.92 / 121.17 / 116.40 / 124.27. Compare all eight with the same
number of passes on release (--spec 3). The cold and repeated call
responses showed 26 of 42 lookup proposals accepted in six windows in
each d_gate2 pass.

### D · Pooled control and extension test, 11:00 UTC

e_repeat completed the eight-pass fixed control with 4,096 more exact
IDs. All eight fixed passes (ref3, e_ref, e_repeat) gave 129.47 / 178.19 /
180.34 on story / code / think. The two d_gate starts combined gave
−0.29% / +3.11% / +3.05%. Across the three free-dialogue chats the
gain was 0.76%, and across all four 1.34%. d_confirm alone gave
+0.56% / +0.69% / +2.23% vs this reference. d_floor alone gave
+0.01% / +0.99% / +0.32%.

d_stop (4051e06f8) matched all 4,096 IDs. It reached 133.02 / 182.65 /
187.20 in three passes. Free dialogue reached 130.35 / 123.15 / 119.95
(mean 124.33, +3.23%), call 128.10 (+6.31%). The four-chat mean was
125.25 (+3.99%). Unlike d_gate, this policy lets the verifier see the
last low-confidence draft. On cold call, eight lookup windows supplied
25 accepted drafts out of 32. Repeat with five more passes, trace the
new build and measure chained suffixes on top of it.

### D · Long-roleplay confirmation, 11:16 UTC

d_stop2 repeated all 4,096 IDs exactly. For a balanced comparison,
e_ref + e_repeat and d_stop + d_stop2 each have two independent server
starts with four cold prompts followed by four repeats per start.
samechats.py checks the order, number of generated IDs and prefix lengths.
The cold prefill rate for these 32,504-token prompts was 3197.54 →
3201.99 tok/s. Using total reported generation time, cold decode was
120.30 → 124.78, repeated decode 120.44 → 125.07. Mean attempts per
256-token reply fell from 274.56 to 231.94, while accepted drafts went
from 119.56 to 115.75. This includes the suffix path in both arms.

Equal-weight means of reported rates across the matched four chats
(harmonic means, all responses the same length) were 120.37 → 124.92
(+3.78%). Restricting to free dialogue gives 120.33 → 124.02 (+3.07%).
Including the earlier fixed ref3 measurements gives +3.71% and +2.98%
respectively. The latter is right at noise. The first and second starts
both have identical inputs and outputs, including the cold/repeated pairs.

The final extension rule measures accepted / proposed MTP tokens over
16 nonempty MTP windows. For the first four windows or below 60%, stop
after one draft unless its probability reaches 0.72. In this range the
cap is two, so the first trial's 46% boundary no longer changes behavior.
At 60%, 75% and 87%, cap at three, four and five respectively and stop
extending when the previous probability is below 0.55. Feed the actual
draft count back to the verifier. An explicit --spec-min-p continues to
apply its own filter. The selected config leaves it unset. No change to
lookup limits, sampling, target logits or graph capture code.

### D · Selected build profile, 11:17 UTC

Nsight Systems strace70 on stopping.bin matched both original trace
requests, 96 story and 12 prompt output IDs. After the first story ID,
95 tokens took 736.28 ms under tracing. All 51,735 kernels had graph
node IDs. There were 46 verifier rounds (17 × 2, 20 × 3, 5 × 4, 4 × 6).
Use the same effective GB/s method and 80 µs cutoff as follow-up 0.
The min–max range reflects unknown expert overlap, and the attention
entry counts Q only. These estimates do not measure physical HBM traffic.

| Adaptive kernel family | µs/output ID | GB/s | % of 900 |
|---|---:|---:|---:|
| q8_v70_kernel dense |1100.6|549.69|61.08|
| native_gu_fused_kernel |753.4|242.62–727.85|26.96–80.87|
| gr_up_q8_kernel |744.8|115.89|12.88|
| gr_down_q8_kernel |599.9|143.89|15.99|
| native_small_mmvq_kernel head |532.0|812.61|90.29|
| native_down_lds_kernel |526.8|173.48–520.43|19.28–57.83|
| native_mmvq_multi_kernel shared |333.0|196.42|21.82|
| q8_v70_kernel head |306.3|817.05|90.78|
| route_and_plan |243.1|0.26|0.03|
| native_mmvq_multi_kernel other |191.0|367.57|40.84|
| gdn_step_norm_multi_kernel |181.8|167.52|18.61|
| native_quantize_q8_1_kernel |168.1|15.46|1.72|
| attn_chunk_kernel_pre75 |144.9|1.73|0.19|
| bf16_f32_mmvf_multi_aux_cta_kernel |132.8|153.49|17.05|
| gdn_ab_multi_kernel |128.5|29.63|3.29|
| native_small_mmvq_kernel other |98.1|507.13|56.35|
| combine |96.4|49.38|5.49|
| gdn_step_commit_layers_kernel |85.2|684.30|76.03|
| bf16_f32_mmvf_multi_kernel |80.7|157.32|17.48|

The single-column vocabulary kernel ran 76 times vs 92 with fixed
--spec 3. It saved 111.8 µs per token at almost unchanged bandwidth.
The denser verifier windows sometimes use the generic multi-column
path, which rose from 98.9 to 191.0 µs per token outside shared
projections. Nsight timing describes the work mix. Use the untraced
runs above to compare end-to-end speeds.

The engine tree matches 4051e06f8. stopping.bin and build-1cat/strata
both hash to ec3c8eb343a4e2fb83fb1cf47d9d0eb8d802d23e07a66e2d5ffc7fcfd3ae833f
(SHA-256). Host window_rule_test passed. All other code paths keep
their existing launch settings. The hardware tests cover the V100 host only.

### E · Chaining with adaptive MTP and final selection, 13:26 UTC

e_stopchain ran on the selected stopping.bin with --lookup-max-t 12,
--lookup-chain 3 and --lookup-chain-min 3. It passed all 4,096 IDs.
Two bench.py passes gave 133.05 / 181.43 / 185.00, a change of +0.14% /
−0.20% / −1.19% vs adaptive alone. Across eight long replies Strata
accepted 8 of 25 chained proposals. The harbor and inn replies accepted
none. The slight additional throughput does not meet the 3% threshold.

| Lookup test, greedy tok/s | tide | inn | watch | call | Four chats |
|---|---:|---:|---:|---:|---:|
| Fixed 3, e_ref |127.60|118.45|114.75|119.95|120.01|
| Fixed 3, consensus |128.00|119.00|115.45|119.85|120.40|
| Fixed 3, chain |127.35|118.50|115.30|120.95|120.37|
| Fixed 3, eight-row limit |127.60|118.65|114.85|119.80|120.05|
| Adaptive, original suffix |130.02|122.82|119.67|127.67|124.92|
| Adaptive, chain |130.00|123.15|120.30|127.95|125.23|

**Keep D with the original suffix settings.** Adding the chain changed
four-chat speed by +0.25%. No E switch is in best.json. That file matches
both d_stop launches and strace70 except for the private log name.
The original fixed release remains available in release.json.

### Follow-up reproduction on the V100 host

Scripts, configs, .ids and .rp logs are in ./cfg.
The raw speed log is results.jsonl. Inspect without a GPU
using the commands below. The fixed comparison includes all eight passes.
The E table uses the contemporaneous e_ref control for the fixed sweep.

```bash
cd ./cfg
python3 aggregate.py ref3+e_ref+e_repeat d_stop+d_stop2 d_gate+d_gate2
python3 aggregate.py e_ref e_cons e_chain e_cap
python3 aggregate.py d_stop+d_stop2 e_stopchain
python3 samechats.py e_ref+e_repeat d_stop+d_stop2
python3 checktrace70.py strace70
python3 strace70-roof.py
```

For a new run, use fresh d_ labels. de.sh calls run.sh for each start
and waits for the grant, flock and empty compute list. It records
the standard six greedy requests, the cold and repeated chats and two
greedy train runs before bench.py. Keep the shared wanted marker present.

```bash
cd ./cfg
touch /run/gpu-wanted
python3 decfg.py d_newfixed release 3
python3 decfg.py d_newroll stopping 6 STRATA_V70_ROLL=1
./de.sh d_newfixed 8 2
./de.sh d_newroll 8 2
python3 aggregate.py d_newfixed d_newroll
```

The cumulative port-1cat.patch in . starts at 8d87588f9.
The incremental port-1cat-de.patch in the config directory starts at
d4806a67e. package.sh applies each to a temporary index and compares
the resulting tree with HEAD. Use only one patch for its matching base.
