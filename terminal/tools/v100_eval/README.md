# the V100 host follow-up evaluation

Run offline preparation from the repository root. Set `D` to a private directory with
`pg1661.txt` and `pg834.txt` from the editions linked in DFLASH-V100.md. The input
generator checks their SHA-256 digests. Set `FIRST` to the first original v1.4 GGUF.

```bash
T=terminal/tools/v100_eval
B=build-v100/quality
P=$VENV/bin/python
TOK=$MODELS/strata-unbound/pack-trunk40/tokenizer
"$P" -B "$T/inputs.py" "$D" "$TOK"
"$P" -B "$T/inputs.py" --supplement "$D" "$TOK"
nice -n 19 "$P" -B "$T/check_pack.py" "$FIRST" $MODELS/unbound14-pack
nice -n 19 python3 -B "$T/build_eval.py" /opt/src/llama.cpp "$B"
```

The loader depends on the local llama.cpp Ninja build and checks expected source
anchors. To build a sensitivity test, specify a separate output directory and append
`--keep q6`, `--keep q8`, `--keep down` or `--keep gate-up`. This leaves those
original weights in place. The alternative overlays are diagnostic and need no new packs.

On the V100 host use the supervised runner in `./cfg/follow` for all GPU work.
Each invocation of `bash run.sh LABEL` waits for the window, locks the device, checks
for other users, and watches the window throughout the run. Use fresh output locations
to preserve earlier results. The following describes the inputs the runner passes.

* `base` invokes the comparator with the original v1.4 first shard, the shared PLE
  second shard, the uniform trunk path (unused in this arm), scratch path, control
  CSV and the four text files in story, rp, code, reasoning order. It writes the
  original token IDs and raw logits, about 5.09 GB total, and checks 64 repeated rows.
* `uniform` reads that scratch file and uses the same arguments with a separate output
  CSV. Confirm 20 overrides in the loader log. Run any partial overlays against the
  same scratch file before reusing it for the supplement. Delete the temporary file
  after validation.
* Roleplay labels select private launch JSON files. The runner passes the config,
  the matching chat JSON, the exact input length and the output path to `roleplay.py`.
  Use one plain run at each length, the production MTP config, then DFlash2 variants.
  Match target weights, KV precision, prefill size and checkpoint parameters.

Recompute the summaries on CPU with `python3 -B "$T/metrics.py" "$D/comparison.csv"`
and `python3 -B "$T/metrics.py" "$D"/rp*.results.json`. For the chat split add
`--split-chat "$D/quality-ids.json"` or use the original `"$B/ref.bin"`. The split uses
Qwen4's specific role token IDs. Supplementary prose has no chat delimiters.

## Original v1.4 with independent gate and up

`check_pack.py` recognizes v7 and checks every routed tensor against the source.
The real-pack CUDA regression is the optional CMake target `mixed_gateup_parity`.
It takes the directory containing `pack-trunk40` and `trunk40.gguf`. The decode
test compares each role with the established equal-type calls on actual expert
rows. The int8 test retains the actual gate and down tensors and substitutes
up rows representable exactly in both types. It compares all 37 output rows,
including a partial tile, byte for byte with the equal-type kernel. A separate
FP16 check compares interleaved rows with independent dequantization.

For the controlled llama.cpp test, build `build_eval.py --mixed` in a new directory.
The `probe` and `overlay` modes take ORIGINAL, PLE, TRUNK, RAW, IDS, PROMPTS in that
order. Use separate RAW and IDS outputs per arm. The overlay must report 120
overrides with identical types and shapes. All dense inputs and the model
implementation are fixed between these two arms.

Use `mixed_eval.py DIR prepare CORPUS TOKENIZER` to prepare `prompts.txt` and
`cases.json`. CORPUS contains the four first-test texts. The Strata arm uses
`mixed_eval.py DIR run CONFIG` and records first-position FP32 logits using
`STRATA_DUMP_FIRST_LOGITS`. Each arm writes LABEL.bin and LABEL.ids in DIR.
`mixed_eval.py DIR compare REFERENCE CANDIDATE` compares full-vocabulary
distributions in nats at the same prompt and reports matching greedy prefix
lengths. The cross-engine result includes differences in implementation and
dense and activation precision. Always distinguish it from the overlay result.
The the V100 host GPU runner for these arms is under `./cfg/mixed`.

For a Strata control reading the original routed weights, run the following
offline with a fresh destination. The source GGUF and PLE paths are read-only.

```bash
"$P" -B "$T/direct_index.py" "$FIRST" "$PLE" $MODELS/unbound14-mixed-pack/pack-trunk40 "$D/raw-reference"
```

Copy the undrafted mixed config to `original.json`. Set `--pack` to the new
directory and `--native` to the first shard symlink inside it. Keep
`--native-dense-gguf`, `--ple-gguf` and the tokenizer unchanged. The index
generator uses the original GGUF directory of tensors, independently of
the split trunk's offsets. Use the same probe and greedy runners under
the GPU guard. Compare `original` against the packed target in both tests.

## Volta PLE cache profile

For the optional v1.4 trial, run from the repository root on the CPU. Use
calibration texts distinct from the evaluation prompts. The tool writes
little-endian uint32 row IDs in descending frequency order. The file contains
no model weights. A 1,024 MiB profile can also serve the two smaller budgets.

```sh
pack=$MODELS/unbound14-mixed-pack
python3 terminal/tools/v100_eval/ple_profile.py \
    --trunk "$pack/trunk40.gguf" --tokenizer "$pack/pack-trunk40/tokenizer" \
    --output toprows.u32 --mib 1024 train.rp train.py.txt
```

With the trial build on one V100 and one slot, use `--ple-io mmap` and set
`STRATA_PLE_HOT_PROFILE` to the absolute path and `STRATA_PLE_HOT_MIB` to
256, 512 or 1024. The rows use 512 bytes each on v1.4. The device allocation
comes before expert-cache sizing. Verify that the log still reports all
10,240 expert slots. Unset both variables for the default path. See
V100-REPORT.md for measured free VRAM and the matched control.
