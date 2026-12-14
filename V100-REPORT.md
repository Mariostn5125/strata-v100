# Lossless v1.4 · the V100 host · 14 Dec 2026 UTC

Branch v100-lossless starts at 39683b26f and merges mixed-gateup 191fd7161 in 13e1806f5. The split trunk and tokenizer now come from $MODELS/unbound14-mixed-pack. This preserves the original routed weights, including unequal gate and up formats. See DFLASH-V100.md for the expert byte checks. “Lossless” here means no additional expert requantization and token parity within Strata. The model's existing quantization remains. Earlier uniform-pack results are historical.

Reference and candidates use explicit direct PLE on SSD, no table preload or RAM lock, prefill 8,192 in private buffers, int8 KV, 262,144 tokens per slot and the 512-thread mixed gate/up setting. Their prompt boundaries follow the mixed reference's private-buffer policy, so the uniform pack's two opt-in equal splits are disabled. The reference executable is ./build-v100/strata, DFlash2 width 8 at 0.35. Added the same memory controls to all launches. The candidate uses build-lossless on CUDA 12.8 with sm_70 Release. The two-slot trial uses the existing v1.4 IQ4_NL MTP drafter in unbound14-pack and 65,536 resident KV cells per session, with --batch-mtp and STRATA_BATCH_DECODE_SHARE=0. No uniform trunk weights are used.

Test files live in ./cfg/lossless. longref.py takes the host lock, checks the grant, time reservations and empty GPU list and monitors VRAM at 200 ms intervals. It uses port 8097. Five fixed greedy requests of 256 IDs precede the extended tests. The earlier archive story/code fixtures are unchanged. Compare the 512 generated IDs per request using the full prompt ID hash as key, independent of slot admission order. Paired decode is the aggregate over the common interval from the later first ID to the earlier last ID.

## Handoff · lossless

Both requested deployment files use **build-lossless/strata**, explicit SSD PLE and 10,240 GPU experts. The mixed pack is larger than the previous uniform version. Auto sizing admitted partial residency on this machine and failed output checks. Keep the explicit slot count. This is a fixed-machine recommendation for an otherwise idle the V100 host.

| File under $MODELS/unbound14-mixed-pack | Mode | Short | 128 Ki | 250 Ki | Minimum free |
|---|---|---:|---:|---:|---:|
| strata-v100-unbound14-lossless-262k.json | DFlash2 story |122.45|107.35|105.60|3,834 MiB|
| same single-slot file | DFlash2 code |172.40|182.30|154.10|3,834 MiB|
| strata-v100-unbound14-lossless-262k-batch2.json | MTP, two simultaneous streams combined |175.41|124.12|103.38|3,088 MiB|

Values are mean decode tokens/s. Each server reproduced **11,264/11,264 IDs** against the mixed-gateup executable at identical 262K SSD settings. The older 32K Job 2 archive has one later difference at think index 190, also seen on the reference itself. Use one slot for per-user speed. Use the paired configuration for overlapping requests, accounting for long prefill stalls.

For sustained long prefill, a separate opt-in single-slot trial at **build-ple/strata-v100-unbound14-lossless-262k-hot1024.json** uses mmap and a 1,024 MiB hot-row allocation. It improved roleplay and code prefill over plain mmap by 19.73% and 10.15% at 250 Ki. There was no material decode gain over mmap. The two production candidates above retain the larger VRAM margin and the fully validated direct read path. No service changes were made.

## PLE calibration · CPU only

The v1.4 GGUF metadata supplies the three hash multipliers, 16 head offsets and vocabularies. Each token requests eight bigram and eight trigram rows. The PLE shard contains 160,003,584 rows. profile_rows.py in the private trial directory ranks rows using 131,831 tokens each from a literary archive (pg1661) and Python sources from strata_control and tools. Calibration excludes the separate pg834 roleplay archive and server.py evaluation code. Stable tie break by row ID. The first profile contained 2,082,950 distinct indices (SHA-256 28f30992b21306b695de4794f454f5fb2796c502c69e2dbef6593c831662e007). For the largest budget only, break zero-frequency ties with the remaining 45,156 calibration code tokens, adding 14,202 indices at the end. Verified the full original prefix byte for byte. The final toprows.u32 has SHA-256 66d18a07b37a3bdc50d6239476a8746ccf9941e32949e153203f8baef3abd35a. Only row IDs are stored in that file.

The trial uses decoded FP32 rows to avoid adding rounding. The first estimate used the older 160-float artifact geometry in the header comments. The v1.4 GGUF specifies 2,048 channels. The compiled row is **128 floats, 512 bytes**, confirmed by the allocation log, so the table below uses the actual capacities. Each 256,000-token input has 4,096,000 lookups including repeats. The held-out texts repeat to length and end with either a railway-station roleplay instruction or the LRU code task.

| Input | Unique rows | 256 MiB (524,288) | 512 MiB (1,048,576) | 1,024 MiB (2,097,152) |
|---|---:|---:|---:|---:|
| Roleplay |1,157,072|38.884%|43.680%|48.375%|
| Python source |1,117,995|35.402%|38.670%|42.005%|
| Prior archive + story |19,991|39.426%|41.303%|43.527%|
| Prior archive + code |19,903|39.424%|41.300%|43.354%|

The original archive fixtures are highly repetitive. Use the roleplay and Python source inputs for the cache comparison. Count actual prompt and speculative verify hits separately, since draft proposals add lookups outside the final output.

## Residency check and builds

The mixed-gateup reference SHA-256 is e47e2ddf5e2476b81e696767cdf6a42e260ae755ebde6c6261830fc7d8e8ee6c. The merged build-lossless/strata digest is 996bccd521e19f4847e92f386b27c4bb3ed4d8cd571ac39bb8a21a099b49b192. The separate build-ple/strata test executable from 4ef7a217b has digest 56cb7c09f0be801805c163135788f4b32d21e742605dbb3691733efa36d95e34.

The first mixed reference pilot (mixedref) used --expert-cache auto with 3,072 MiB requested reserve. It allocated 10,107 of 10,240 slots. Decode missed experts, and the same short inputs with limits 256 and 512 disagreed at output indices 11 (code) and 57 (story), zero-based. The first 512-token runs were 134.3 code and 95.3 story. The SSD probe also warned at 13,412 rows/s. Stopped the pilot and excluded its outputs from the reference. Require --expert-cache 10240 in subsequent configurations and check the actual allocation. The physical free memory guard remains independent of the requested reserve.

The two 10,240-slot reference starts (mixedextra, residentref) repeated the five standard 256-ID answers exactly. The partial-residency pilot differed from full residency at 11, 75, 74, 31 and 30 on code, story, math, data and text. The 10,240-slot log reports 18.29 GiB of expert weights and 4,062 MiB free after loading. The PLE reference uses mixedextra for roleplay. Its initial Python source request was stopped because the tokenizer counted 256,094 tokens. Literal control-token strings in source listings must be tokenized as ordinary user text. Recut the input with special-token parsing off for user content, checked 256,000 IDs, and updated the hit table. The RP hash and the calibration profile did not change.

## Lossless single-slot result

Published $MODELS/unbound14-mixed-pack/strata-v100-unbound14-lossless-262k.json. This uses the merged DFlash2 binary, direct PLE and full int8 KV on device. verifydeploy.py confirmed the tested args, environment and files. Only private configs on loopback 8097 ran. Use ./terminal for the launch layer. As in the previous handoff, the deployment file specifies port 8091 for an operator-controlled switch.

solo matched residentref and mixedextra on 5 × 256 standard IDs and 2 × 256 extended IDs (3,165 and 13,615 input tokens). Both 512-token passes of every story/code input matched residentref, **8,192/8,192**. The first 256 IDs of short 512-token requests also agree with the 256-token checks on the full-residency reference. No early divergence. Additional replay of Job 2's distinct five raw prompt-ID arrays also matches the fresh mixed-gateup 262K server, 1,280/1,280. Comparing that reference itself to the archived 32K dfmixed512.launch.ids.json gives first differences none, none, **190**, none, none in code, story, think, SQL and science order. The archived run used direct engine GEN commands, 32K and RAM PLE. The fresh comparison uses otherwise identical 262K SSD serving conditions for both binaries.

| Input | Story prompt | Story decode, both runs | Mean | Code prompt | Code decode, both runs | Mean |
|---|---:|---|---:|---:|---|---:|
| Short | — |108.8 / 136.1|122.45| — |158.3 / 186.5|172.40|
| 32,768 |3002.55|91.6 / 129.2|110.40|2999.20|156.2 / 197.3|176.75|
| 131,072 |2812.45|90.4 / 124.3|107.35|2810.65|172.3 / 192.3|182.30|
| 256,000 |2627.30|90.9 / 120.3|105.60|2626.85|137.4 / 170.8|154.10|

Peak 28,933 MiB used and minimum 3,834 MiB free for both solo and residentref. Rates are tokens/s. Requested prefix reuse was zero. Second-pass decode was consistently faster. Direct PLE retains its bounded row cache across requests, and startup probes were slow (9,111 and 9,901 rows/s).

| Two bench.py passes | Code | Story | Think | 3,274 prompt | 13,324 prompt |
|---|---:|---:|---:|---:|---:|
| residentref |156.53|95.43|182.95|2471.45|2920.15|
| solo |171.03|97.50|185.12|2865.30|2989.75|

These are sampled runs with different warm-up histories. Treat them as launch observations. No kernel gain is inferred. The earlier 191/133/222 result was measured with RAM PLE at 32K.

## Lossless two-slot result

Published $MODELS/unbound14-mixed-pack/strata-v100-unbound14-lossless-262k-batch2.json. The two-slot server matched all 1,792 standard and extended IDs, 1,280 Job 2 replay IDs and 8,192 paired IDs against the fresh reference. Its only difference from the separate 32K archive is again think at 190. The log confirmed two MTP slot drafters, 10,240 experts resident, 29,679 MiB peak used and **3,088 MiB minimum free**. Both slots accepted 256,000 prompt IDs and generated 512 IDs each in both passes. PLE stayed on SSD. Streaming int8 KV uses approximately 7.74 GiB of pinned host memory across the two slots and solo session.

| Input per slot | Pair prompt | Story decode | Code decode | Aggregate decode | Overlap s | Pair wall s |
|---|---:|---:|---:|---:|---:|---:|
| Short | — |79.59|95.81|175.41|5.32|6.52|
| 32,768 |2939.12|64.13|77.82|141.96|6.59|29.83|
| 131,072 |2749.18|56.37|67.75|124.12|7.49|104.44|
| 256,000 |2536.95|46.80|56.58|103.38|9.02|212.76|

The pair prompt rate includes scheduling through both first tokens. Decode uses only the overlap after both prompts, excluding prefill stalls. This setting can pause the first stream for about 101 seconds when another client fills 250 Ki. Choose the single-slot configuration unless concurrent requests are needed. Both JSONs were checked against their test copies. Production and the existing service were left alone.

- Single-slot JSON SHA-256 378fc6565b13c557a51849125ea81f1424e93b2e0eda84cab9021daf36a9e63c
- Two-slot JSON SHA-256 7126e8e39fee69da961678ff8519e36454682144cb3c5d31713c2e3e5292cc7d

## Hot row experiment · 256,000-token RP and code inputs

A separate binary, build-ple/strata, implements the sm_70 single-slot trial. STRATA_PLE_HOT_MIB selects the VRAM budget and STRATA_PLE_HOT_PROFILE names the ordered uint32 row index file. It requires --ple-io mmap. The host sorts the selected IDs, decodes them in bounded blocks using PleTable and uploads the original float values. The host index maps row IDs to GPU slots. During prompt and verify gathers the reader looks up each row, packs the remaining SSD mmap reads into a pinned buffer, and sends a small row directory with the misses. A warp per head copies the requested floats into the existing PLE input. The graph uses the same fixed device pointers across replays. Other PLE reads retain the normal reader. No full-table copy or RAM lock. The page cache remains under OS control.

The baseline disk run uses the recommended lossless binary with direct PLE and its existing bounded host cache. Compare against both direct and an unlocked mmap control to separate the I/O policy change from the effect of VRAM hits. Two 512-token continuations per workload at temperature zero. The same full prompt hashes and all output IDs are checked against the corresponding 262K mixed-gateup reference. Unlike the low-diversity archive benchmark, these held-out inputs expose PLE I/O bottlenecks. The two passes share the same engine session. System page cache is not flushed between servers. These results include storage variability.

### Measured budgets

All three VRAM runs, the mmap control and disk passed all 1,792 fixed and extended IDs plus 2,048 evaluation IDs per setting. Each budget kept all experts resident. Hits count actual lookups in the PLE gather, including unaccepted tokens in speculative verify. Mean hit fractions are rounded to two decimals. The engine tested slightly fewer than 256,000 prompt IDs in the prefill gather because it handles the last five in the suffix.

| VRAM budget | RP prompt hits | RP verify hits | Code prompt hits | Code verify hits | Preload s | Peak MiB | Min free MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct SSD | — | — | — | — | — |28933|3834|
| mmap, 0 MiB | — | — | — | — | — |28933|3834|
| 256 MiB |38.88%|33.20%|35.40%|26.09%|23.42|29189|3578|
| 512 MiB |43.68%|36.40%|38.67%|28.71%|9.06|29445|3322|
| 1,024 MiB |48.38%|40.44%|42.01%|30.64%|29.81|29957|2810|

| Setting | RP prompt | RP decode 1 / 2 | Mean | Code prompt | Code decode 1 / 2 | Mean |
|---|---:|---|---:|---:|---|---:|
| Direct SSD |1522.20|61.3 / 82.2|71.75|1681.75|110.1 / 109.7|109.90|
| mmap, 0 MiB |1655.30|111.2 / 113.9|112.55|1751.20|148.9 / 151.0|149.95|
| 256 MiB |1509.00|91.2 / 117.4|104.30|1760.70|114.5 / 153.7|134.10|
| 512 MiB |1600.55|116.2 / 117.3|116.75|1846.00|154.7 / 152.0|153.35|
| 1,024 MiB |1981.95|113.8 / 114.9|114.35|1928.90|153.6 / 152.0|152.80|

Rates in tokens/s at 256,000 input IDs. Minima were observed during the 250 Ki requests. The 1,024 MiB budget adds 23.8% RP prefill and 4.5% code prefill over 512 MiB, with decode inside 3% and 512 MiB less headroom. It leaves 250 MiB above a conservative 2.5 GiB free target. Cold startup cost is separate. The 256 MiB arm reported 745,780 major faults on the first roleplay request and zero on the repeat. Warmth matters, including for direct SSD. A faster repeat alone does not establish a cache win.

The CPU tool terminal/tools/v100_eval/ple_profile.py reproduced all 2,097,152 ordered indices byte for byte from the private train.rp and train.py.txt files. Test configs hot256, hot512 and hot1024 use the same selected prefixes. The per-budget timings are in .loads and .engine.log files under ./cfg/lossless, alongside disk, mixedextra, residentref, solo, dual and cold.

### Decision relative to the same mmap binary

| Budget | RP prompt | RP decode | Code prompt | Code decode |
|---|---:|---:|---:|---:|
| 256 MiB |−8.84%|−7.33%|+0.54%|−10.57%|
| 512 MiB |−3.31%|+3.73%|+5.41%|+2.27%|
| 1,024 MiB |+19.73%|+1.60%|+10.15%|+1.90%|

Keep only the 1,024 MiB configuration as an opt-in **prefill** improvement. Both prefill passes beat both no-cache passes by more than 3% on both workloads. The 256 and 512 MiB trials failed at least one workload. The large gains in decode vs direct SSD mostly came from the I/O path and warm state. The no-cache mmap control (label cold) was run last and reported zero major faults on these four long requests. This control is warm despite its filename. No cold-start guarantee. At the measured rates, the 29.8 s preload can outweigh the time saved on one code request. Avoid this allocation for the two-slot server.

The opt-in JSON lives alongside its executable and the 8 MiB row ID file in ./build-ple. SHA-256 of the JSON is 3dee89f5b45f97279e09ea8e901aa76dc07cdd2680668c17d1cf76c31859ba5e. Compared with hot1024, only the profile location, deployment paths, binding and private test variables changed. The profile copy was verified byte for byte. It uses no table lock. The 1,024 MiB variant passed the seven prompts and two passes of the RP/source pair. The broader archive and Job 2 replay suite applies to the direct SSD candidates.

The last GPU server stopped and released the shared lock at 13:22:52 UTC. Other jobs still need the shared wanted marker. Launch copies were verified with verifydeploy.py. Use audit.py with residentref for solo/dual, and mixedextra,residentref for the held-out cache trials. checkfixed.py and replaycheck.py cover the independent fixed sets. Raw timings, config copies and scripts are in ./cfg/lossless. The incremental patch v100-opt.patch is relative to 39683b26f, and v100-lossless.patch is its named copy. The full diff against 68d642db5 is in ./cfg/lossless/v100-lossless-full.patch.

# Archive · earlier uniform pack, SSD PLE and long context · 14 Dec 2026

The following sections use the requantized GGUF and have been superseded for lossless deployment.

Branch v100-fast-dflash starts at v100-strata-main 8d87588f9. The baseline runtime is the previously checked v1.4 uniform GGUF pack. Existing RAM results below are historical. The new tests explicitly choose SSD-backed PLE. An omitted --ple-io permits the residency policy to lock the entire table. Explicit mmap prevents that promotion and allows normal OS page caching. Explicit direct requests unbuffered reads.

## Deployment choice

Use the serve layer in `./terminal` with **one** of these configs under `$MODELS/unbound14-pack/`. Both specify port 8091 for an operator-controlled deployment. Only private copies ran on port 8097. The existing service, binary and production config were left untouched.

- **Recommended for one active chat** — `strata-v100-unbound14-262k.json` uses DFlash2 spec 8, confidence 0.35, int8 KV entirely on the GPU and direct SSD PLE. At 256,000 input tokens, story averaged 121.25 tok/s and code 157.95. Minimum free VRAM was 5,418 MiB.
- **When two simultaneous chats are required** — `strata-v100-unbound14-262k-batch2.json` uses MTP spec 3 with --batch-mtp, the corrected Volta chunking option and 65,536 resident KV cells per session. Both slots allow 262,144 tokens. Minimum free VRAM was 4,674 MiB. Expect about 7.74 GiB of pinned host KV. STRATA_BATCH_DECODE_SHARE=0 pauses one stream while the next prompt loads, roughly 98 seconds for a second 256,000-token input here. Prefer the one-slot config for latency-sensitive work.

**Scope of exactness** — The reference is unmodified main on the previously prepared v1.4 uniform GGUF pack. Preparing that pack requantized 20 of 120 routed tensors. The ID checks establish parity on that pack only. The original mixed-type source GGUF is outside this comparison. The first batch trials below failed extra long-prompt checks. Use only the corrected two-slot results for deployment.

## Preparation

Merged . dflash-sm70 at ffee9ef9a, merge commit de2048b2b. Both repos share 68d642db5. The combined CUDA 12.8 sm_70 Release build is build-fast-dflash/strata, SHA-256 849f3a7ce5381e8ce4e781dd5a0f551ca711b676309183322efd616b0f370918. All seven terminal DFlash2 tests passed. The previous binary and RAM configuration were preserved for comparison. Tests use ./cfg/gguf/follow.py, port 8097, private logs, the host grant and /run/gpu.lock. The driver requires an empty nvidia-smi compute PID list before starting a server. NVML samples free and used VRAM every 200 ms during each run with a stop guard at 2850 MiB.

The long input fixtures use the same tokenizer and chat wrapper as the greedy prompts. Unique archive prefixes prevent continuation of a previous fill. Each input ends with the original story or code instruction. Token counts including the chat template were checked on CPU for 32,768, 131,072 and 256,000. The batch engine allocates two slot sessions in addition to the solo session. Full int8 K/V alone costs 2.58 GiB per session at 262,144 tokens. Use the existing KV streaming support where needed to maintain free VRAM. PLE and KV are separate allocations.

## Unlocked SSD PLE · 32,768 context

Use explicit `--ple-io direct`. Updated the previous 32K MTP launch copy in unbound14-pack/strata-v100-unbound14-fast.json. The original RAM JSON remains at ./cfg/gguf/fast-ram.json for reference only. All disk tests use the same validated PLE shard. Both settings matched 1,280/1,280 IDs against g14main and had 8,024 MiB minimum free VRAM. Speeds are tokens/s over two bench.py runs each.

| 0.1.79 MTP spec 3 | Code | Story | Think | 3,274 prompt | 13,324 prompt |
|---|---:|---:|---:|---:|---:|
| Previous RAM table |176.19|130.85|177.69|2971.72|3092.27|
| ssdmap, unlocked mmap |61.05|32.80|73.47|1942.95|2548.10|
| ssddir, explicit direct |173.25|126.12|176.78|2967.55|3094.65|
| Direct vs previous |−1.67%|−3.61%|−0.51%|−0.14%|+0.08%|

Direct opens the SSD reader and releases the mapping. The engine's default bounded row cache is enabled. No PLE table lock or full-table preload. The read probe reported 358,462 rows/s. mmap was sensitive to page faults, with thousands of major faults per request and 0 MB of expert reads during decode. Story rose from 20.1 to 45.5 tok/s across its two runs but remained well below direct. The RAM numbers are from the prior session, so small differences include session variance.

## Merged sm_70 engine · 32,768 context

DFlash2 used the Q4_0 selector pack from $MODELS/dflash2-pack, --spec 8, --draft-conf 0.35, block-input taps, English draft vocabulary and no fallback. The log confirmed the drafter was active without MTP. MTP used the v1.4 IQ4_NL drafter and --spec 3. Both use direct PLE, the same V100_EQUAL and Q8 switches and private prefill buffers. Two bench.py passes per start. Every start reproduced all 256 IDs for each of code, story, math, data and text. Minimum free VRAM was 8,154 MiB DFlash2 and 8,024 MiB MTP.

| Arm | SSD probe rows/s | Code | Story | Think | 3,274 | 13,324 |
|---|---:|---:|---:|---:|---:|---:|
| ssdmtp |351369|177.25|125.08|179.35|2976.45|3088.55|
| ssddf |13549|156.90|93.85|185.07|2509.10|3029.00|
| ssddf2 |212903|180.97|128.18|223.90|2906.30|3102.05|
| ssdmtp2 |77226|176.03|126.95|175.15|2909.40|3092.10|
| MTP pooled | |176.64|126.01|177.25|2942.92|3090.32|
| DFlash2 pooled | |168.94|111.01|204.49|2707.70|3065.53|

The first DFlash2 start warned of slow direct reads. The repeat ran both servers in reverse order under one exclusive lock. DFlash2 then gained 2.81% code, 0.96% story and 27.83% think. Its pooled think gain was 15.37%. Keep both observations. The first run cannot establish the drafter's isolated cost. The think case is a train problem with thinking tags disabled.

## One slot · 262,144 context · direct SSD PLE and full int8 KV on device

The 262K recommendation is $MODELS/unbound14-pack/strata-v100-unbound14-262k.json. This uses the merged build with DFlash2, 8,192 prefill and 3,584 MiB requested reserve. STRATA_OWNED_PRICE=exact prices the real prefill scratch, STRATA_PF_W16_CACHE_MIB=0 keeps extra FP16 weights out, and --conversation-cache-mib 0 disables parked conversations. It keeps all 10,240 experts resident. Only the test copies ran on localhost port 8097. Deployment settings match ctxdf except for host, port, log, cwd and test isolation variables.

Each cell averages two requests, temperature zero, 512 output tokens each. The same 61-token story instruction is used for short decode. Long inputs include the story task following synthetic records. No prompt reuse was reported. Long rates include all prompt tokens.

| Test | DFlash2 prompt | DFlash2 decode | MTP prompt | MTP decode |
|---|---:|---:|---:|---:|
| Short | — |137.45| — |129.60|
| 32,768 |3126.90|130.40|3103.45|121.55|
| 131,072 |2916.00|126.35|2912.40|114.15|
| 256,000 |2698.85|121.25|2697.35|113.15|

ctxdf peaked at 27,349 MiB used, 5,418 MiB minimum free. ctxmtp peaked at 27,709 MiB, 5,058 MiB minimum free. DFlash2 led decode at every depth, +10.7% at 128 Ki and +7.2% at 250 Ki, with near-equal prompt rates. Both matched all 1,280 fixed greedy IDs against unmodified main. Comparing the two drafters directly, all 4,096 generated IDs across the eight fill tests also matched. The 262K choice is based on those same-output measurements. The earlier 32K sampled tests still show the cost of slow SSD reads.

### One-slot code cross-check

ctxdfcode and ctxmtpcode repeat that protocol with the 53-token code task and its archive-prefixed versions. Both also matched **4,096/4,096** IDs against unmodified main (ctxrefcode). Including the story runs, each drafter matched 8,192 long-test and short-test IDs in addition to the five fixed prompts. The code runs had the same peak VRAM as the story runs.

| Input | DFlash2 prompt | DFlash2 decode, both runs | DFlash2 mean | MTP prompt | MTP decode, both runs | MTP mean |
|---|---:|---|---:|---:|---|---:|
| Short | — |183.3 / 183.8|183.55| — |165.3 / 170.0|167.65|
| 32,768 |3111.60|147.6 / 178.2|162.90|3079.60|151.2 / 157.5|154.35|
| 131,072 |2912.45|164.6 / 193.6|179.10|2909.35|154.6 / 162.5|158.55|
| 256,000 |2695.95|144.2 / 171.7|157.95|2697.90|149.7 / 155.8|152.75|

DFlash2 leads short code and both 128 Ki passes. The second pass is faster on all three long code tasks, particularly with DFlash2. At 32 and 250 Ki MTP wins the first code pass, so treat the mean advantage there as uncertain.

## Two slots · setup and scheduling

Each server uses `--batch 2 --max-context 262144 --kv int8 --kv-resident 65536` and direct SSD PLE. The engine provisions a solo session as well as both slots. KV streaming keeps 65,536 cells per QSA layer on device and the full KV backing in 2.58 GiB of pinned host memory per session, approximately 7.74 GiB total. This memory holds conversation state. The PLE table stays on disk. A pair of HTTP clients starts at a barrier. Each asks for 512 greedy IDs, one story and one code request, with different prefixes and no prompt cache. Timing comes from the engine's token iterator before HTTP buffering. The five fixed 256-token checks run serially on each server, so they exercise the solo path. Paired output comparisons are separate.

With the engine's default STRATA_BATCH_DECODE_SHARE=0.5, the first writer gets half a chunk's reading time between chunks of the second input. On the first 131,072-token pair, one answer ended 32.92 seconds before the other emitted its first token. To measure concurrent decode, also test all three modes with STRATA_BATCH_DECODE_SHARE=0. This pauses the first writer during the other prompt read. It can cause long stalls for interactive users. Aggregate decode counts IDs strictly after the later first token through the earlier last token, divided by that overlap. Paired prompt rate divides total input tokens by elapsed time from the first engine entry to both first tokens, including admission and scheduling. It is an effective user workload rate.

### Default interleaving · MTP for solo requests, no slot drafts

ctxplain used 27,963 MiB peak and had 4,804 MiB minimum free. All five fixed prompts matched. Two passes at each depth. Signed overlap is negative where the first answer finished before the second began. Wall time includes both clients' HTTP work from request to completion.

| Input per slot | Pair prompt tok/s | Aggregate concurrent decode tok/s | Overlap s | Wall s | First story difference vs solo |
|---|---:|---:|---:|---:|---:|
| Short | — |154.86|6.58|7.09|none|
| 32,768 |2588.04|131.86|2.33|30.64|33|
| 131,072 |2670.65| — |−32.78|103.06|none|
| 256,000 |2538.77| — |−84.16|207.80|31|

The early differences repeated in both passes. Indices start at zero. The existing Volta equal-chunk option runs only for a solo engine. In ctxdf the long prefill segments use 8,191, 8,192 and 8,000 as the respective chunk sizes. Two-slot engines normally read in chunks of 8,192. The two depths with different chunk boundaries are the two that failed the extra story check.

### Synchronized batch drafts · STRATA_BATCH_DECODE_SHARE=0

All three arms passed all five fixed prompts. Each arm matched all 8,192 paired IDs from ctxplain, including its differences from solo. The logs confirmed two MTP slot drafters (one proposal per slot, 44 MiB of private state each) in ctxbatch and two DFlash2 slot drafters (23 MiB each) in ctxbdf. Both loaded all 10,240 experts via mmap into the GPU cache. ctxbatch emitted a host-memory warning pricing an additional 16.9 GiB expert arena before reporting mmap. The runs completed. Allow for the pinned KV requirements on this 24 GiB host.

| Mode | Peak MiB | Min free MiB | Short total | 32 Ki total | 128 Ki total | 250 Ki total |
|---|---:|---:|---:|---:|---:|---:|
| MTP solo only, no slot drafts (ctxplain0) |27941|4826|154.53|135.32|119.03|105.67|
| MTP spec 3, --batch-mtp |28093|4674|180.79|145.49|127.54|110.34|
| DFlash2 spec 8, STRATA_BATCH_DF2=1 |28549|4218|174.03|145.16|127.54|107.08|

| Mode and input | Pair prompt tok/s | Story tok/s | Code tok/s | Both first IDs by s | Wall s |
|---|---:|---:|---:|---:|---:|
| No slot drafts short | — |77.30|77.23|0.48|7.10|
| No slot drafts 32 Ki |3065.64|67.63|67.69|21.38|29.01|
| No slot drafts 128 Ki |2856.82|59.49|59.54|91.76|100.61|
| No slot drafts 250 Ki |2625.19|52.83|52.83|195.03|205.06|
| MTP short | — |83.80|96.99|0.50|6.35|
| MTP 32 Ki |3033.58|67.93|77.56|21.61|28.91|
| MTP 128 Ki |2851.51|58.72|68.82|91.93|100.78|
| MTP 250 Ki |2620.38|50.17|60.18|195.39|205.85|
| DFlash2 short | — |71.92|102.10|0.46|6.75|
| DFlash2 32 Ki |3083.26|60.30|84.86|21.26|28.64|
| DFlash2 128 Ki |2858.73|48.54|79.00|91.70|100.49|
| DFlash2 250 Ki |2624.54|40.43|66.64|195.08|205.47|

Means cover two pairs per cell. Each pair's story and code rates are measured over the same concurrent interval. DFlash2 helps code and MTP helps story in this workload. Totals at 32 and 128 Ki are inside the noise band. MTP keeps 456 MiB more free than DFlash2 and has the higher short total. Relative to no slot drafts, --batch-mtp adds 17.0%, 7.5%, 7.1% and 4.4% aggregate decode. At the two longest depths prefill dominates total wall time.

### Additional long references against unmodified main

ctxref and ctxrefcode use build-strata-base/strata with MTP spec 3, direct PLE, 262,144 int8 context and the original prefill borrowing policy. Each reference generated 512 greedy IDs per depth in one pass. Both solo drafters reproduced all 4,096 story IDs per arm across the two repetitions. The first differences below occurred in **every** paired arm above, including the no-draft control, in both passes. Reject those two-slot configurations for exact service.

| Input | Story first difference | Code first difference |
|---|---:|---:|
| Short |none|none|
| 32,768 |33|35|
| 131,072 |none|none|
| 256,000 |31|0|

Testing the same Volta split points for two slots in a separate executable. The prompt reader already uses the planned chunk as its yield grid. The trial extends the existing private-buffer path to two slots only with STRATA_V100_EQUAL_BATCH=1 in addition to STRATA_V100_EQUAL=1. It leaves the solo binary and the default scheduling policy unchanged.

### Equal prompt splits · two 262,144-token slots

The MTP run with slot drafts (ctxequal) matched **8,192/8,192** paired IDs against ctxref and ctxrefcode, and **1,280/1,280** fixed IDs against g14main. The log shows 8,191 and 8,000 token chunks for both prompts at the previously failing depths. This is a correctness fix for two-slot testing. It is gated separately and has no independent speed claim. At the longest input the corrected answer changed, making the old batch speed an invalid target for a same-output comparison.

The batch executable is build-fast-dflash/strata-eq2, SHA-256 50f265042282b0cf1da1085b7c72802f8a4eb0572d4ddce8feb90bccc9453b19. It uses the two compile and link commands for generate.cpp from Ninja with a separate object and output name. The tested source is identical to the committed generate.cpp. All libraries and CUDA objects are shared with the one-slot build. For a fresh build from this branch the ordinary strata target includes the option.

### Final two-slot results with matched output

Each mode below matched **8,192/8,192** paired IDs and **1,280/1,280** fixed IDs. That covers two complete passes of story and code, including 256,000 prompt tokens **per client**. No differing index. The test measures fill and short continuations, without testing retrieval quality or an entire 262,144-token generation. The 200 ms VRAM samples were always above the 2.5 GB floor.

| Two-slot mode | Peak MiB | Min free MiB | Short total | 32 Ki total | 128 Ki total | 250 Ki total |
|---|---:|---:|---:|---:|---:|---:|
| ctxequalplain, no slot drafts |27941|4826|154.11|133.39|117.68|103.92|
| ctxequal, --batch-mtp |28093|4674|181.23|149.10|126.93|105.02|
| ctxequaldf, DFlash2 per slot |28545|4222|169.40|147.90|125.41|103.09|

| Mode and input | Pair prompt tok/s | Story tok/s | Code tok/s | Both first IDs by s | Wall s |
|---|---:|---:|---:|---:|---:|
| No slot drafts short | — |77.02|77.09|0.48|7.12|
| No slot drafts 32 Ki |3063.10|66.69|66.70|21.40|29.13|
| No slot drafts 128 Ki |2855.49|58.81|58.87|91.80|100.76|
| No slot drafts 250 Ki |2609.67|51.91|52.01|196.19|206.52|
| MTP short | — |83.98|97.25|0.49|6.31|
| MTP 32 Ki |3072.31|70.05|79.04|21.33|28.50|
| MTP 128 Ki |2846.65|58.44|68.49|92.09|101.00|
| MTP 250 Ki |2605.10|47.84|57.17|196.54|207.32|
| DFlash2 short | — |70.53|98.87|0.45|6.98|
| DFlash2 32 Ki |3066.52|59.96|87.94|21.37|28.92|
| DFlash2 128 Ki |2858.99|47.93|77.48|91.69|100.65|
| DFlash2 250 Ki |2610.05|40.68|62.42|196.16|207.18|

Select MTP for two streams. Aggregate gains over no slot drafts were 17.6%, 11.8%, 7.9% and 1.1%. At 250 Ki the three totals are within noise. DFlash2 is faster for the code stream and slower for story. Its initial SSD probe warned at 14,355 rows/s, though the measured long prompt rates stayed close to the other two arms. Repeated archive content can benefit from the bounded PLE row cache. Measure with the actual SSD workload before extrapolating these rates to arbitrary text.

### Audit trail

- Test drivers, fixtures and evidence are in ./cfg/gguf. follow.py and longref.py generated the configs. strand.py recorded raw IDs and times. Labels above identify .json, .raw, .loads, .mem, .engine.log and .run files as applicable. verify.py checks the five fixed prompts. exact_pair.py compares to ctxref and ctxrefcode. pair_report.py reports concurrent rates, with streams identified by distinct leading IDs. The 32K bench.py records are in results.jsonl.
- verifydeploy.py verified the deployment files against ctxdf, ctxdfcode and ctxequal. The one-slot JSON SHA-256 is b4ced9ce84a80999d39ca934d62a392ad8cc10e5d207d0fbe2502bcf15d2154a. The two-slot JSON SHA-256 is 8e84cb20a0cdf93b2378e6e3be3640d3b4789a74a010ec404e4ab258880aacdf.
- v100-opt.patch is relative to 8d87588f9. The complete diff from origin/main 68d642db5 is ./cfg/gguf/v100-fast-dflash-full.patch. Generated launch files and model data live outside git.

# Archive · GGUF v1.4 · main strata program on the V100 host

The following numbers were taken with RAM PLE on v100-strata-main. The file named strata-v100-unbound14-fast.json in this history now specifies direct SSD I/O. Use the 262K configs above for deployment.

## Final GGUF result · 14 Dec 2026 UTC

The tested launch config is `$MODELS/unbound14-pack/strata-v100-unbound14-fast.json` for `./terminal`. It selects `./build-strata-fast/strata` (0.1.79, SHA-256 `9bf5974ec30767e24a574107830e655647b13c443e3c5330db0133ee91ca7d4c`). The config retains production's port 8091 for a future operator-controlled switch. All tests used separate configs at 127.0.0.1:8097. The service and existing models were left alone.

**Exactness covers the prepared uniform pack.** Stock Strata requires matching gate/up formats. The v1.4 source violates this on 11 layers. As documented below, building the production-shaped baseline required lossy Q4_K conversion of 20 of the 120 routed tensors. No claim of parity with the original mixed GGUF, v1.3, or the standalone Balanced model.

### Throughput in tokens/s

| Workload | Shipped 0.1.74 | Main 0.1.79 | Final | vs main | vs shipped |
|---|---:|---:|---:|---:|---:|
| Code | 164.94 | 164.55 | **176.19** | +7.07% | +6.82% |
| Story | 119.95 | 113.76 | **130.85** | +15.02% | +9.09% |
| Think | 169.06 | 165.55 | **177.69** | +7.33% | +5.10% |
| 3,274-token prompt | 2329.90 | 2187.58 | **2971.72** | +35.85% | +27.55% |
| 13,324-token prompt | 2756.57 | 2713.50 | **3092.27** | +13.96% | +12.18% |

All three arms used the same v1.4 runtime and the 200 W V100 in one GPU session. Each column covers two fresh starts, two bench.py runs per start, eight 512-token samples per decode case and four samples per prompt length. Comparisons use unrounded means. Main uses g14main3 and g14main4 interleaved with the final g14fast and g14fast2 runs. Shipped uses g14ship and g14ship2. Sampled decode varies with draft acceptance and clocks. A cold-file outlier affects main's first pair, shown separately in the session notes. Across all eight main passes including that pair, rates in table order were 162.66, 113.71, 165.71, 2089.60, 2574.21.

The supplied v1.3 ranges were 146–154 code, 105–112 story, 150–166 think and 1250–1400 / 2470–2530 prompt. All final means exceed those ranges. The model revision also changed, so the same-pack columns above are the engine comparison.

### Correctness

Temperature zero, 256 output IDs per input. The first mismatch was absent for every case below. Counts compare raw IDs and require identical input IDs. Both final starts and both shipped starts matched unmodified main on all five fixed prompts. The extended set was checked on the clean final binary against main.

| Prompt | Code | Story | Probability | JSON lines | Geology | 3,165 input | 13,615 input | 30,924 input |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Matching IDs |256|256|256|256|256|256|256|256|

### Reproduction and limits

- Build on the V100 host with `./cfg/gguf/build.sh build-strata-fast` from this branch. CUDA 12.8, sm_70 and two low-priority jobs. The reference executable remains in build-strata-base.
- Keep production's native GGUF, MTP spec 3, expert profile, automatic cache, mmap, int8 KV, 32,768 context and 8,192 prefill. The config adds `--no-prefill-borrow` and `STRATA_V100_EQUAL=1` for private prompt scratch with balanced chunks. This is the only retained engine source change. It avoids evicting experts and preserves the tested long-prompt boundaries.
- Keep `--ple-io ram` for the PLE table and set `STRATA_TSUM=0`, `STRATA_Q8_V70=1` to dispatch main's unrolled Volta Q8_0 verifier GEMV. All 10,240 experts fit. The RAM lock can lengthen loading and shrink the conversation cache. Benchmark results exclude loading time.
- Recheck before changing the prefill size, memory budget, model or batching. Token checks sample eight inputs, with one near the context limit. CPU share, multi-GPU and concurrent decoding were outside this test. The next decode target is dense Q8 bandwidth. The next prompt target is the Q4_K int8 expert kernel.
- The driver, inputs, logs and ID files are in `./cfg/gguf`. Benchmark data is in `results.jsonl`. Only run GPU work under the host grant and lock. The patch `v100-opt.patch` is relative to 68d642db5.

### Additional trials

The 512-thread expert switch (g14nt) reached 158.68 / 114.67 / 171.53 decode and 2908.10 / 3089.85 prompt. Reducing the lookup limit to 8 re-enabled GDN_SPLIT. g14short gave 168.25 / 119.03 / 170.32 and 2978.85 / 3088.70. Added to the clean final settings, g14fast8 gave 174.43 / 125.58 / 178.28 and 2958.20 / 3087.00. All three passed the five greedy checks. Neither switch added a clear win over the chosen settings. Keep the existing lookup window.

New job 2026-12-13, branch v100-strata-main from origin/main 68d642db54d4e41054f74ff09d9d173dbcaa446d (engine 0.1.79). The archived standalone section at the end is preserved from v100-opt-main. It is a different engine and model format. The GGUF baseline starts with unmodified engine sources. The previous patch is saved at ./cfg/v100-opt-main.patch.

The last test server stopped at 01:25:27 UTC. Port 8097 was clear and no test process remained. The shared GPU request marker was removed after the DFlash queue also finished. The launch JSON was checked for matching arguments, executable, tokenizer, runtime environment and valid paths against g14fast. The production copy uses the requested output directory and omits the private test home and test-only cleanup setting.

## Experiment log and CPU preparation

Build with ./cfg/gguf/build.sh build-strata-base. It targets strata with CUDA 12.8 sm_70, q4_lite geometry, Release, portable, native experts and Q6K support, tests off, CUDA_VISIBLE_DEVICES empty, nice 19 and two Ninja jobs. Retain the baseline for greedy token and speed comparisons. The production 0.1.74 binary and service on 8091 are untouched.

Inputs were downloaded into $MODELS/unbound14-gguf. Before conversion require DL_DONE and verify all three SHA256SUMS.txt entries, including shard 2 from unbound-q4km. The only new model directory is $MODELS/unbound14-pack. A full production-equivalent runtime needs about 22.53 GB including the 21.23 GB trunk, 0.78 GB pack and 0.52 GB draft. Native expert offsets point into trunk40.gguf. Do not duplicate experts or PLE. Used the repository's make_profile.py --no-base --n-layer 40 --n-expert 256, qwen4_split_gguf.py, iq_pack.py --compat-bf16 and qwen4_mtp_rt.py --experts iq4_nl. Conversion and integrity driver in ./cfg/gguf/prepare.py.

## Port audit

The GGUF build links native_mmvq.cu, iq_kernels.cu and prefill/gemm.cu. No q4lite S8_K packed GEMM is on its path. The Q4_K routed decode uses native_gu_fused_kernel and native_down_lds_kernel with fused mode 8 under the sm_70 defaults. New upstream PDL dispatch, 512-thread variants and additional subwarp modes invalidate the older gate/up and down patch. Port the 2048 / 512 specialization to the actual CUDA launch path. Check which kernels run in a graph trace.

i8h_volta.cuh already scales tensor-core results in registers via mma.sync.m8n8k4. Its tile excludes Q4_K because of the per-32 minimum. Test adding the missing correction in the same order as the dp4a path. Dense prompt packing must preserve GGUF quantization and BLAS order. The standard CUDA readout already has opt-in Q8_0 plane packing. For fully resident experts also test private prompt scratch to avoid evicting and refilling slots.

## GGUF preparation and reference boundary

The unmodified 68d642db5 engine linked in build-strata-base/strata (SHA-256 c4a0dd73b8c1d73c29d558344b846d9fbe93a429e9c9243441374a3006f1d902). No MMQ in this engine. Its own prompt kernels and the FP16 path are enabled. CUDA arch 70, STRATA_VERIFY_MAX_T=8. No service changes.

The source GGUF header has unequal gate/up types at layers 0–9 (Q4_K/Q6_K) and 39 (Q6_K/Q8_0). The stock iq_pack.py expert_layout rejects this at layer 0. Production has 40 Q4_K/Q4_K layers. Added an opt-in --uniform-q4-k to terminal/tools/qwen4_split_gguf.py for this production geometry. Pass /opt/src/llama.cpp/build/bin/libggml-base.so, the existing CPU library used by the V100 host's uniform conversion. The splitter directly emits one trunk, keeping 100 Q4_K expert tensors and requantizing 18 Q6_K and 2 Q8_0 tensors in FP32 one expert at a time. This is a lossy pack conversion. Existing dense split logic and the stock splitter default are unchanged. No GPU dependencies in ldd on libggml-base.so.

CPU validation in ./cfg/gguf/olduniform.py compared experts 0, 127 and 255 in all 120 trunk tensors of the old GGUF to Unbound-Q4KM-uniform-00001-of-00002.gguf. All 360 matched byte for byte. The uniform intermediate postdates production and sampled converted tensors differ from the live v1.3 trunk (oldtest.py, inspectold.py). It is not evidence of identical v1.3 weights. Performance on v1.3 is historical context. Exactness here compares the same prepared v1.4 pack across engines. Five upstream split tests passed. make_profile.py wrote 10,240 ranked pairs identical to the production profile. The old PLE SHA-256 is 4efe6316660dd33f098820555c7f94b5c4d8c895421185b228314be08c8fd651. The manifest check below confirmed reuse.

Trial STRATA_V100_MOE on sm_70 only, off by default. Bit 1 specializes the fused gate/up loop counts and row stride for 2048 × 512. Bit 2 replaces down staging with 4 warps per CTA, four rows per warp and warp_sum of S27 dp4a products. Requires two Q4_K matrices, fused mode, no hot/cold split, at most 128 entries and no 512-thread override. Pending trace, token and speed gates.

Trial STRATA_V100_Q4_MMA=1 extends tile 5 to Q4_K pairs. Stage one scaled activation sum per group of 32 using dp4a, then apply the same minimum correction FMA after each scaled dot product. The tile already scales in registers. Automatic threshold is 160 entries per expert. Test long prompts separately. Off by default.

Trial STRATA_V100_HEAD=1 repacks the 2048 × 248320 Q8_0 head in split planes. Loads aligned int2 pairs and reproduces the four warp partial sums per lane for one to five columns. The head is shared by the trunk and drafter. Off by default.

Candidate build-strata-opt/strata linked with the three trials, SHA-256 a20c685fc4fa9ed010a425ce31bacf469f7ca91523c53e03d0824cef3c44f543. The packed head is deregistered before any host spill. Offline cuobjdump on the sm_70 objects shows 32 registers for the 1/4-column head, 64 for fused gate/up, 56 for down, 119 for either Q4_K MMA projection and no local memory or stack allocation for those kernels. This establishes compilation only. At 21:20 UTC the download was about 2.6 GB into shard 1. No GPU measurements yet.

DL_DONE at 22:01 UTC. All three SHA-256 digests match unbound14-gguf/SHA256SUMS.txt. Shard 1 is 363ff3fa2e4011d227aedf2504eb733fa77ab11c8d95f65a9e33f184da21d52b and the Q8_0 MTP is 4f2d1ff42524235f1bd1dc51a6a9a133febf9026b0c5cb1148734898ca9c6e9e. Use the existing shard 2 directly. Rechecked the splitter with GGML_BASE_LIB=/opt/src/llama.cpp/build/bin/libggml-base.so. All seven tests passed including new coverage for unsupported formats, incomplete rows and two-expert Q6_K and Q8_0 conversions. The benchmark driver checks /run/gpu-ok and also locks /run/gpu.lock for each server lifetime to serialize with the V100 host's DFlash queue.

## Runtime artifacts

Conversion completed at 22:17 UTC with nice 19 and CPU-only tools. $MODELS/unbound14-pack contains trunk40.gguf (21,226,937,504 bytes, 1,021 tensors and 320 splits), pack-trunk40 (786,178,346 bytes including tokenizer), expert-profile.bin (81,944 bytes), mtp-rt-iq4nl (520,699,584 bytes) and the launch config. All 40 native layout rows have types 12/12, 1,769,472 bytes per expert and checked file bounds. No separate trunk experts.bin. The drafter stores 256 IQ4_NL experts, 26 dense tensors. iq_pack used --compat-bf16 (140 exact and 242 rounded conversions, max reported error 0.00781). About 1.5 GiB remains on $MODELS. No intermediate model copies.

The initial provisional strata-v100-unbound14-fast.json used the main terminal, unmodified sm_70 executable and production arguments with the new paths. Only the test copies under ./cfg/gguf ran, with localhost port 8097, private home and separate logs.

## GPU session starting 14 Dec 00:06 UTC

Using the shared lock and server copies on 127.0.0.1:8097. Main loads all 10,240 experts in 16.88 GiB, the Q8_0 head is 540,344,320 bytes and the IQ4_NL MTP takes 546 MiB. The resident graph is active. Of 21 sm_70 switches GDN_SPLIT is dropped because the default lookup window of 12 exceeds the build's 8. Every layer uses the int8 prompt kernels. Prompt scratch borrows 1,453 slots (2.39 GiB) despite full residency. The first 13,324-token request read 6,439 MB of expert data, including 1,658 MB from storage. On the second pass storage fell to 213 MB. Treat cold-start comparisons with caution.

g14main is the token reference. Five prompts in ./cfg/gguf/main.py (code, story, math, data, text), temperature zero, 256 raw engine token IDs each, no thinking. For speed each label covers two bench.py runs, each with two 512-token samples per decode case and one 3,274/13,324-token prompt pair. Results append to results.jsonl.

| Arm | Code | Story | Think | 3,274 | 13,324 |
|---|---:|---:|---:|---:|---:|
| v1.3 production, supplied range | 146–154 | 105–112 | 150–166 | 1250–1400 | 2470–2530 |
| g14main pass 1 |169.2|123.3|173.6|1679.8|1494.6|
| g14main pass 2 |147.4|103.3|155.3|2148.6|2734.4|
| g14ship 0.1.74, v1.4 pack |164.55|119.33|168.85|2295.95|2759.60|
| g14own main --no-prefill-borrow |164.95|118.35|169.53|2960.90|3087.05|

Both arms exactly matched the five fixed prompts. The private buffers kept all experts resident but changed the 13k benchmark answer from 3 to 11 tokens. On two additional 256-token greedy checks at 3,165 and 13,615 input tokens the first divergence was none and **41**, respectively (zero-based). Reject g14own. In serve, the borrowed path's lend() balances the chunks, while owned buffers skip that step and take the full 8,192. Trial STRATA_V100_EQUAL=1 keeps the equal cut for the resident path via the existing force_chunk plan. Check both long prompts and the short set.

## Controlled comparisons on the v1.4 pack

A fresh main pair (g14main2) avoids the first pair's cold long-prompt outlier. Read rates in tokens/s, two complete bench.py passes each. Only compare decode for decode changes, prompt for prompt changes. Story varies appreciably between restarts.

| Arm | Code | Story | Think | 3,274 | 13,324 | Verdict |
|---|---:|---:|---:|---:|---:|---|
|g14main2 unmodified|163.20|114.03|167.25|2069.05|2755.35|Repeat reference|
|g14moe|156.18|106.90|151.75|1947.85|2677.30|Slower decode|
|g14head|162.15|112.68|165.57|2345.70|2794.00|No decode gain, costs 515 MiB|
|g14mma|165.75|118.08|169.82|2326.25|2772.60|Long prompt +0.63%, test without I/O|
|g14eq|161.93|118.67|164.95|2940.45|3104.65|Prompt +42.12% and +12.68%|

Each row matched all five sets of 256 IDs. g14eq also matched all 512 additional long-prompt IDs (g14longeq, first difference none/none). The 13,615-token prompt again read 13,610 prefill tokens as two 6,805-token chunks before the five-token suffix. Both benchmark passes at 13,324 prompt tokens also restored the three-token completion and read 13,319 prefill tokens in chunks of 6,660. At this stage the provisional config selected --no-prefill-borrow with STRATA_V100_EQUAL=1.

## Kernel timing

Nsight Systems g14pro, unmodified main, CUDA graph nodes enabled. NVTX marks surround each request and its first yielded ID. Story from first ID to completion covers 95 generated tokens, 46 verifier windows. The prompt from input dispatch to first output covers 4,313 input tokens. These are summed GPU kernel microseconds per token with profiling overhead and possible stream overlap. They exclude any idle CPU or storage time.

| Decode kernel or family | µs/token | Prompt kernel or family | µs/token |
|---|---:|---|---:|
| Q8 dense multi-column MMVQ, excluding head |1786.9| i8_kernel |131.2|
| wait_flag_ge_kernel |1733.5| prompt_attn_v70_kernel |36.7|
| native_gu_fused_kernel |794.5| gdn_rec_cols_pipe_kernel |25.7|
| Q8 single-column head |643.9| CUTLASS Kernel2 |25.1|
| gr_down_q8_sm70_v2_kernel |572.4| Volta FP16 256×128 |14.4|
| gr_up_q8_split_v2_kernel |563.0| gr_write_norm_rs_kernel |13.5|
| native_down_lds_kernel |544.8| bf16_to_f16_kernel |12.1|
| Q8 multi-column head |470.8| block_scores_thread_kernel |10.6|
| route_and_plan_256x8_m4_kernel |231.4| gr_mix_r_kernel |8.8|
| gdn_step_norm_multi_kernel |184.5| Volta FP16 128×128 |7.6|

The all-resident verifier waits on host PLE rows before layer 1. The median wait in this short cold trace was 4.11 ms per window. Test keeping PLE in RAM and earlier flag publication separately. The dense prompt path uses native Volta tensor operations. g14pack added STRATA_PF_W16_CACHE_MIB=2048 to g14eq, reaching 2985.75 and 3104.30 prompt tokens/s with 2,048 MiB more VRAM (26,518 vs 24,470 MiB). All five greedy outputs matched, but no prompt gain above noise. Decode 166.70/123.22/173.00 cannot be attributed to this prompt-only change. Reject.

## Selection for a clean build

The private-buffer retest g14eqmma reached 2622.95 / 3047.80 prompt tokens/s, below g14eq. The extra per-block scale correction did not produce an end-to-end win for Q4_K. Remove the trial MMA, MoE and packed head changes from the final engine, retaining the experiments in git history. g14early (STRATA_VERIFY_EARLY_PLE_FLAG=1) gave 159.00/114.30/162.78 decode and 2946.35/3093.15 prompt. Reject. g14ple (--ple-io ram) gave 167.03/123.60/171.10 decode, +3.15%/+4.15%/+3.73% against g14eq, and 2977.65/3093.75 prompt. These three arms each matched all 1,280 greedy IDs. Check the RAM option against another trace and a fresh binary. The clean build in build-strata-fast uses the same flags as build-strata-base. Restrict the equal-cut option to explicit prefill sizes.

## Decode options on resident prompts

g14profple used the same NVTX boundaries and 46 verifier waits as g14pro. With --ple-io ram, median wait was 4.496 µs (previously 4,108 µs), total wait per output token 11.03 µs (previously 1,733.47 µs). The table stays locked, costing about 13.1 GiB of host memory while running. The observed automatic conversation cache fell to 3,328–4,096 MiB from up to 8,192 MiB. This setting is specific to the RAM and model on the V100 host. The trace is diagnostic, with the speed comparison made by bench.py.

| Arm over g14eq | Code | Story | Think | 3,274 | 13,324 | Interpretation |
|---|---:|---:|---:|---:|---:|---|
|g14q8 STRATA_Q8_PACKED=1|164.53|117.88|167.70|2971.65|3084.55|110 matrices, 1275 MiB extra, no gain|
|g14v70 STRATA_TSUM=0 STRATA_Q8_V70=1|169.62|124.50|179.93|2942.20|3089.30|Unrolled 2–4-column Q8_0 GEMV, +4.76% code and +4.91% story|
|g14combo same and --ple-io ram|174.12|124.88|178.07|2955.55|3087.75|Retest in clean build|

All three matched 1,280/1,280 IDs. The stock Q8_V70 launcher declines when TSUM is active. The log confirmed the unrolled GEMV ran after overriding both switches. g14ext regenerated the two long references and added a 30,924-token input. Both prior long references reproduced.


---

# Archive · earlier standalone Balanced task on branch v100-opt-main

## Final result · 2026-12-13 19:57 UTC

Use `./build-main-opt/strata-q4-lite`. An identical executable is also in `./build-v100/strata-q4-lite`. The unmodified reference is `build-main-base/strata-q4-lite`. All three build paths are separate from the deployed binaries. The retained code is in `engine/src/q4lite/q4_moe.cu` only. No trial environment switches are needed.

**All 1280 required greedy IDs match unmodified 0.1.79 and shipped 0.1.76.** The two additional long-prompt comparisons match all 512 IDs against unmodified main. First divergence is absent on each prompt. The CLI uses --chunk 8192 but retains the reference's 4096 effective limit. The 8192 implementation failed at zero-based index 13 on the 13615-token prompt and was removed. The standalone host has no --mmap-experts option. All experts fit on the card.

### Paired results in tokens per second

Same V100 session, two pairs per build, four complete bench.py passes per build. Each decode mean covers eight 512-token samples, each prompt mean covers four measurements. Gains use unrounded means. The sampled decode workload varies with MTP acceptance. The first pair alone was inside the approximate 3% noise band for code and story. The pooled means clear the threshold and same-token measurements support the direction. No confidence interval is claimed.

| Workload | Shipped 0.1.76 | Main 0.1.79 | Optimized 0.1.79 | vs main | vs shipped |
|---|---:|---:|---:|---:|---:|
| Code | 111.44 | 114.14 | 119.42 | +4.63% | +7.17% |
| Story | 73.39 | 73.36 | 76.34 | +4.06% | +4.02% |
| Think | 122.64 | 126.06 | 132.19 | +4.86% | +7.79% |
| Prompt 3274 | 945.33 | 946.12 | 1696.03 | +79.26% | +79.41% |
| Prompt 13324 | 883.75 | 883.85 | 1502.78 | +70.03% | +70.05% |

| Second pair | Code | Story | Think | 3274 prompt | 13324 prompt |
|---|---:|---:|---:|---:|---:|
| s76check | 110.97 | 73.55 | 122.78 | 945.40 | 883.60 |
| b79check | 113.50 | 73.22 | 125.75 | 946.20 | 884.30 |
| t79final | 120.80 | 77.45 | 130.95 | 1697.00 | 1503.30 |

The retained combination (MSQV) specializes FP32 routed expert GEMV, uses a single synchronous weight stage, converts S8 weights only as needed for packed prompt GEMM, and scales CUDA 12.8 sm_70 WMMA accumulators directly in registers. Code from 7a5196ecf and the final engine tree are identical. The archived MSQV build and the rebuild have different binary hashes. Both independently passed all seven prompts. The exact final binary SHA256 is `f576e45da8b6b96da95932217fbc82a2fbb9c76d85c8d8b237ff17359321153d`.

### Reproduction and remaining work

Build from the branch using the baseline commands below with build-main-opt as the output directory. Reserve build-main-base for the original revision only. Use ./cfg/t79final.json as the launch configuration on the test port. Both speed sets used bench.py and results.jsonl. For a CPU-only summary run the following in ./cfg.

```sh
python3 means.py b79speed,b79check s76speed,s76check t79msqv,t79final
python3 compare.py b79speed s76speed t79m t79s t79q t79v t79sq t79msq t79msqv
```

Raw token arrays, prompts, launch copies, per-run logs, timing summaries, the layout probe and two Nsight traces are under ./cfg. Compare b79.ids.json, s76.ids.json and t79final.ids.json, plus longbase.ids.json and longfinal.ids.json. The GPU request file was removed after the servers stopped and port 8097 closed. The production service and $MODELS were left untouched.

Future work should isolate whether the early 8K difference originates in target chunking or draft slicing. Recheck the fragment mapping before changing the architecture or CUDA version guard. Further decode work could target the remaining raw S8 GDN and shared expert projections while preserving the original reduction order. Only the V100 host, the specified model and single-slot configuration were measured. The sections below are the chronological trial record, including discarded experiments.

## Experiment log

Retargeted 2026-12-13 18:44 UTC. Branch `v100-opt-main` starts at `68d642db54d4e41054f74ff09d9d173dbcaa446d` (origin/main, engine/CMakeLists.txt 0.1.79). The previous branch remains at `7263a7cc5`, tagged `v100-opt-0174`. Its Git merge base with this checkout is `067c61cde`. The old patch is archived under ./cfg/v100-opt-0174.patch. No earlier model numbers enter this comparison.

## Build and evaluation

The model README calls for the standalone `strata-q4-lite`. The baseline uses the CUDA 12 release recipe with only architecture 70. This project sets CMAKE_CUDA_ARCHITECTURES from Q4LITE_CUDA_ARCH. The optional Q4LITE_BW_Q4 is off in the CUDA 12 package and here.

```sh
cd .
export PATH=/usr/local/cuda-12.8/bin:$PATH
export CUDA_VISIBLE_DEVICES=""
cm=terminal/.venv/lib/python3.13/site-packages/cmake/data/bin/cmake
nice -n 19 "$cm" -G Ninja -S engine/src/q4lite -B build-main-base \
  -DCMAKE_BUILD_TYPE=Release -DQ4LITE_CUDA_ARCH=70 -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DQ4LITE_VENDORED_ZSTD=ON -DCMAKE_CXX_FLAGS=-DSTRATA_GGUF_MAIN_DISABLED=1 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
nice -n 19 "$cm" --build build-main-base --target strata-q4-lite -j2
```

Use $MODELS/unbound14-strata with --model Qwen4-35B-A3B-Unbound-Balanced.strata, --mtp Qwen4-35B-A3B-Unbound-MTP.strata, --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf, --spec 3 --kv int8 --max-ctx 32768 --chunk 8192. The stock CLI clamps this to 4096. No --mmap-experts in this engine. Its loader manages GPU slabs and the other tiers. Config copies and logs live under ./cfg, localhost port 8097. Keep /run/gpu-wanted until done. Require both the Balanced completion marker and /run/gpu-ok before running.

Compare raw greedy token IDs against the unmodified main build at temperature zero (Python, story, probability, JSON lines, geology, 256 tokens each). Report the first zero-based difference against it, including for shipped 0.1.76. Reject early differences (<64). Run bench.py twice per arm with results.jsonl in the same session. Only retain correct gains beyond the ~3% noise band.

## Port review from source

The new host links q4lite and ling32 kernels and a subset of shared attention and GDN sources. It omits program/generate.cpp, iq_kernels.cu and native_mmvq.cu. None of the four GGUF patches can run here verbatim.

| 0.1.74 experiment | Decision on main |
|---|---|
| Avoid borrowed expert slots | Drop the old fix. The standalone host allocates its own prompt buffers and plans resident slabs separately. Review the 4096 clamp since q4_attn.cu now slices norm and RoPE at 65535 rows. |
| Q8_0 head packing | Drop duplicate packing. S8_K already supports packed int8 values and FP32 group scales. Adapt the warp idea to q4_gemv.cu for the target head and the MTP vocabulary prefix. Preserve the FP32 activations and split order. |
| Q4_K decode dots | Replace the GGUF-specific math. The S_K per-pair path in q4_moe.cu dispatches up to eight codes, with a generic runtime K and two rows per warp. Investigate specializing the 2048 / 512 shape. |
| Q4_K MMA minimum | Drop the minimum correction. These formats already use the Volta WMMA path in ling32_dev.cuh. Improve the work per tile without changing the order of the high and low terms. |

q4_engine.cu selects tensor cores for dense batches from 32 tokens, grouped experts for large prompts and FP32 activation dots for small windows. CUDA graphs already cover MTP and verify windows. sm_70 skips the newer int8 tensor-core route and programmatic dependent launches. QSA prompt attention includes the dedicated sm_70 kernels. Verify the actual dispatch on the GPU before attributing time.

## Offline port checks

Before touching the baseline tree, staged the proposed source edits in ./cfg/ports. The CPU check ./cfg/check-values.py simulated byte permutation on all four byte positions. All 1024 signed S8 values and 496 unsigned S2 through S6 cases matched the original float values, including all half-unit offsets. The subsequent multiply and sum order must still pass the GPU token checks.

The original 4096 limit remains for the reference. Although norm_rope_rows slices long prompts, moe_gu and moe_dn still have a fallback with N times top_k in grid.y. At 8192 × 8 this reaches 65536. A chunk experiment needs to handle that fallback and check memory residency. In particular build_packed_s8 may be skipped if any experts live on the host. A change to chunk size that removes packed heads can also change the MTP vocabulary path.

## Trial H · packed vocabulary head

Unmodified build completed at 18:55 UTC with no engine source difference from 68d642db5. Baseline SHA256 is 2554580f1eeb76f63951eef77c7ad1672adf0775eeec525096dbe064bf4b4084 at build-main-base/strata-q4-lite. Do not rebuild it from the modified tree.

STRATA_V100_HEAD=1 selects one warp per row for packed S8_K with K=2048, at least 32768 rows and 1–4 tokens. Load eight signed weights via uint2 and eight FP32 activations via two float4 loads. Form signed float values by byte permutation. Hold the even and odd superblock sums separately through the XOR reduction, then add them in the same order as the stock two-warp version. Removes a shared array and block barrier. DP4A remains off because quantizing activations changes this calculation. GPU validation pending.

## Trial M · routed decode and verify

STRATA_V100_MOE=1 selects the 2048 × 512, top-8 specialization for up to 16 tokens, FP32 inputs and default table mode. Keep the two rows per warp and FP32 FMA order, fold the matrix strides, loop limits and token indexing, and unpack four unsigned weights simultaneously with an exact factor of two before inserting each byte into a float with a half-unit ULP. Other shapes and activation types take the existing paths. GPU validation pending.

H/M built successfully at 19:05 UTC (same recipe as baseline, build-main-opt). Saved ./cfg/hm/strata-q4-lite with SHA256 947cecfbc01907744cef0cd4870477eb9c33bb079bfeb04445848a014419d62d. Use one switch at a time. Offline cuobjdump -res-usage on sm_70 reports 48 → 32 registers for the one-token head and 72 → 52 for four tokens. Routed gate/up goes from 79 → 56 registers, down from 79 → 44. All have zero local and stack bytes. This is a compilation result only.

## Trial S · prompt staging

On sm_70 the shared-memory copy is synchronous. Stage just the current superblock after the preceding group's final block barrier. Preserve the high/low FP16 WMMA sequence and FP32 group scaling. For 64 tokens and mode 0, the S4 shared allocation falls from 50944 to 41984 bytes, S5 from 55040 to 44032 and S6 from 59136 to 46080. Each fits twice into 96 KiB, subject to the other occupancy limits. Use this build with H and M disabled for the isolated staging test. GPU validation pending.

Trial S built at 19:10 UTC. Saved the binary as ./cfg/stage/strata-q4-lite (SHA256 32265f9a781a9961d277f2e3633a99f69480c5701a3df743271c36f01e9cdf98). Restored the two-stage source for an independent chunk test. Commit 07ccb42fb contains the single-stage diff.

## Trial C · longer target chunks, bounded draft scratch

STRATA_V100_CHUNK=1 allows an explicit chunk up to 8192 for single-slot sm_70 MTP serving. The QSA wrapper already splits the excessive row count. Split the fallback expert grid across y and z when N × top_k exceeds 65535. Keep the 8192 target workspace and graph allowance, process draft prompt rows in 1024-token slices carrying the same KV, request a draft only from the last slice. The existing estimate of 0.4323 MiB per draft row saves about 3098 MiB of reserve against naive 8192. Check startup for actual experts and packed S8 residency, check long prompts for changed logits. This is separate from the single-stage WMMA trial.

## GPU session starting 19:16 UTC

C built at 19:15 UTC (9e58daf640182b85123273090cda6678821628c4f496d8669122da45ea4a59d4, ./cfg/chunk). Both permission and completion files present before server launch. Terminal needs vocab.json, merges.txt and token_type.json. Converted the supplied v1.4 HF tokenizer with terminal/tools/strata_tokenizer.extract_hf(pre="qwen35"), following terminal/setup.py, to ./cfg/tokenizer. Set STRATA_KEEP_LEFTOVERS=1 for all servers. Baseline log b79.engine.log confirms spec 3, 32768, int8 and requested chunk 8192 clamped to 4096. All 10240 experts resident (18.2 GiB), 1.44 GiB of packed S8 copies, 1836 MiB draft scratch + KV. Balanced expert directory counts by gate/up and down code are 4320 S4/S5, 2400 S3/S4, 1680 S6/S6, 1120 S5/S6 and 720 S6/S8.

The five prompts have 53, 61, 52, 55 and 52 input IDs. b79.ids.json and s76.ids.json show 256 output IDs each at temperature 0, with no differences for any prompt. Shipped BUILD.json reports 0.1.76, CUDA 12.9, sm_70 included. All test binaries use the same server and copied configs on 127.0.0.1:8097.

### Nsight Systems 2024.6.2

./cfg/pro.nsys-rep, pro.sqlite, group.py. CUDA graph node tracing with NVTX at request, first emitted token and end. Times below are summed GPU kernel microseconds per token including concurrent kernels. The first interval includes the first generated token. Trace overhead makes these unsuitable for comparing throughput.

| Story after first token (95) | µs/t | 4313-token prompt to first | µs/t |
|---|---:|---|---:|
| k_gemv routed FP32 | 3042 | k_tc_dense S8 | 546 |
| gemv_sk_kernel | 1366 | k_tc grouped | 304 |
| k_s8_split trunk | 1077 | gdn_chunk_wmma_kernel | 92 |
| k_s8_split head | 867 | gemv_f32_rows_kernel | 52 |
| k_hc_up_mix_n | 755 | prompt_attn_v70_kernel | 40 |
| gemv_f32_kernel | 673 | k_grouped tail | 24 |
| gemv2_swiglu_kernel | 527 | k_split_act | 16 |
| All kernels | 11454 | All kernels | 1151 |

Head rows identified by grid.x ≥ 16384, including 124160 and 32768 for full and draft heads. The routed GEMV accounts for 26.6% of decode time by kernel sum. Dense and grouped WMMA account for 73.9% of prompt time. This also motivates trying the existing STRATA_Q4_PACK_S8=1 switch (P) which sends dense prefill through k_tc_dense_p without the raw weight stages and changes which trunk tensors use packed decode.

## Throughput and decisions

Groups are means in tokens per second. Each arm uses two complete bench.py passes, each of which runs two 512-token generations per decode case and one measurement at each prompt length. Each speed server runs with the unmodified generator (the greedy logger restores the original function after five prompts). Exact per-run data in results.jsonl.

| Arm | Code | Story | Think | 3274 prompt | 13324 prompt | First differing output index, code / story / math / data / text |
|---|---:|---:|---:|---:|---:|---|
| b79speed main | 114.8 | 73.5 | 126.4 | 946.0 | 883.4 | reference |
| s76speed shipped | 111.9 | 73.2 | 122.5 | 945.2 | 883.9 | all identical |

Trial C is archived at c8b632b2b and its binary remains under ./cfg/chunk. Restore H/M source before preparing another independent prompt test.

## Trial V · register scaling in Volta WMMA

A tiny device probe (./cfg/layout.cu) initialized all accumulator slots and stored the 16 × 16 fragment on the V100 host with CUDA 12.8. The 256 coordinates all matched the mapping in q4_moe.cu. In dense and grouped GEMM, assign the scale rows and columns according to this layout, read the floats from the accumulator directly and scatter once at the end. This removes a per-group shared tile round trip and warp barriers. Limit the mapping to CUDA 12.8 sm_70 because it relies on the implementation layout. No change to MMA or scale accumulation order. Validate independently.

| Trial | Code | Story | Think | 3274 prompt | 13324 prompt | First differing output index, code / story / math / data / text |
|---|---:|---:|---:|---:|---:|---|
| t79p existing in-place packing | 116.5 | 75.6 | 134.3 | 1378.5 | 1270.7 | 223 / 95 / same / same / 68 |
| t79m fixed MoE | 119.8 | 76.3 | 136.1 | 942.3 | 882.6 | all identical |

P clears token 64 but changes three samples and only improves code/story by 1.5% and 2.8%. Its 45.7% and 43.8% prompt gains motivate reusing packed data solely in prompt GEMM while preserving all decode reductions. M improves code by 4.36%, story by 3.84%, think by 7.72% over main, with both prompt means within 0.5%. Keep M for the combined run.

V saved at ./cfg/vreg/strata-q4-lite (SHA256 b2643beaf98531f9eaedec498d1985ec653c13b9c11704bdd68398c1fd6ba2a0). Restore the standard fragment layout for the independent packing trial.

## Trial Q · packed prompts with baseline decode

On sm_70 send S8 dense GEMM to the existing packed WMMA implementation. Reuse any packed copy. For raw-only matrices in prompts of 512 or more tokens, repack into the per-stream workspace at each call and fall back to raw WMMA if memory is short. Release the workspace with the other prefill buffers. This avoids changing the decode dispatch or keeping extra copies of all model weights. No change to the GDN, shared expert or other GEMV reductions.

| Trial | Code | Story | Think | 3274 prompt | 13324 prompt | First differing output index |
|---|---:|---:|---:|---:|---:|---|
| t79s single stage | 113.7 | 73.5 | 128.0 | 1052.2 | 979.5 | all identical |
| t79h one-warp head | 114.2 | 73.4 | 123.7 | 944.0 | 884.3 | all identical |

S improved prompt speed by 11.22% and 10.87%. H was flat to slower across workloads despite the register savings. Removed H. Q built with SHA256 682db642ccf9f7f4a69a8a439793ce6c807cb8ebe453743b3bb95382cd661d68, saved in ./cfg/prompt.

### SQ

Combine single-stage raw WMMA with packed prompts. Compare directly against Q to measure the incremental benefit on the grouped experts after dense GEMM no longer uses the raw kernels.

| Trial | Code | Story | Think | 3274 prompt | 13324 prompt | First differing output index |
|---|---:|---:|---:|---:|---:|---|
| t79c inactive 8K guard | 113.7 | 71.9 | 122.0 | 945.5 | 883.0 | all identical |
| t79q prompt-only packing | 116.5 | 75.1 | 127.0 | 1370.7 | 1259.5 | all identical |

Q retained nearly all the in-place packing benefit (+44.88% and +42.57%) with no greedy differences. SQ saved in ./cfg/sq/strata-q4-lite at 125c545dd.

### C2

The t79c log still says clamped to 4096. bw::device_profile returns kOff when Q4LITE_BW_Q4 is disabled in this build. Exclude C as an 8192 result. Restore its isolated source for C2 and query cudaDevAttrComputeCapabilityMajor and Minor directly. Verify both MTP slices and the actual prompt chunk in the logs.

| Trial | Code | Story | Think | 3274 prompt | 13324 prompt | First differing output index |
|---|---:|---:|---:|---:|---:|---|
| t79v register WMMA | 115.2 | 75.1 | 127.3 | 998.8 | 928.3 | all identical |
| t79sq staged + packed | 113.4 | 73.0 | 129.2 | 1593.0 | 1425.6 | all identical |

SQ delivered +68.38% and +61.38% prompt speed over main. Versus Q the stage cut still adds 16.2% and 13.2%. V alone added 5.58% and 5.08%. Save C2 as ./cfg/chunk2/strata-q4-lite and restore SQ for combination testing. MSQ uses the SQ binary with STRATA_V100_MOE=1.

### MSQV

Test the complete sm_70 combination with M enabled automatically for the supported shape. Compare the incremental register-layout optimization against MSQ. Upstream hardware and unsupported shape dispatch are unchanged.

| Trial | Code | Story | Think | 3274 prompt | 13324 prompt | First differing output index |
|---|---:|---:|---:|---:|---:|---|
| t79c2 actual 8192 | 113.5 | 74.6 | 129.6 | 946.0 | 942.9 | all identical |

C2 logged 8192 of 13324 tokens at the first prefill boundary, all 10240 experts resident, 1.44 GiB of packed copies and 506 MiB of MTP scratch + KV. Both long-prompt measurements were 942.9 (+6.74%). This justifies testing C2 together with the kernel changes.

### Full combination

Integrate C2 on top of MSQV (7a5196ecf). Use the explicit --chunk 8192 request instead of a trial environment flag. The larger chunk applies only on sm_70 in single-slot MTP serve mode. The draft slice stays at 1024. This candidate needs no trial environment variables.

| Trial | Code | Story | Think | 3274 prompt | 13324 prompt | First differing output index |
|---|---:|---:|---:|---:|---:|---|
| t79msq fixed experts + SQ | 121.0 | 77.6 | 131.4 | 1591.9 | 1425.3 | all identical |
| t79msqv with register scaling | 118.1 | 75.2 | 133.4 | 1695.1 | 1502.2 | all identical |

Adding V to MSQ improves both prompt means another 6.5% and 5.4%. In this first MSQV speed pair, code and story are only 2.85% and 2.35% above main. M's independent result and MSQ both exceeded 3% on both workloads. Recheck with a second full set of paired references and report all measurements.

### Long-context rejection

As an additional check, ./cfg/long.py prepends 120 and 510 shipment records to the story, for 3165 and 13615 input IDs. Greedy generation is 256 tokens each. Compared raw IDs against longbase. The official short checks do not exercise an 8192 boundary.

| Variant | 3165 input | 13615 input |
|---|---|---|
| C2, only chunk changes | identical | first difference 13 |
| full, MSQV + C2 | identical | first difference 13 |
| MSQV, stock clamp | identical | identical |

Reject C2 and the full 8K combination. Stopped the full combination at this correctness failure. No speed claim for it. Restored MSQV, which takes --chunk 8192 and honors the same 4096 limit as the two reference engines. No change to CLI, MTP scheduling, attention, KV, graph settings or model files survives.

## Repeat profile and verification

Nsight proopt.nsys-rep used the same requests, markers and graph-node tracing as pro.nsys-rep. The story trace shows 1722 four-token calls per projection in both versions. The actual specialized kernel ran. Long prefill now spends more time on grouped experts than dense GEMM.

| GPU kernel sum, µs/token | Main | MSQV |
|---|---:|---:|
| Story routed GEMV | 3042.4 | 2573.7 |
| Story full + draft heads | 867.3 | 866.8 |
| Story all kernels | 11453.9 | 11017.9 |
| Prompt dense GEMM (packed + raw) | 545.8 | 187.1 |
| Prompt grouped WMMA | 304.4 | 192.1 |
| Prompt attention | 40.0 | 40.1 |
| Prompt all kernels | 1150.7 | 687.5 |

The fixed greedy server logs for b79 and t79msqv also give a same-token sanity check. Code 123.7 → 131.0 tok/s, story 78.0 → 82.6, probability 119.6 → 125.6, JSON 125.1 → 132.2, geology 86.7 → 91.4. These use 256 tokens and are separate from the 512-token sampled bench.py results.
