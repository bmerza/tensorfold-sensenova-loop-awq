# Troubleshooting

Symptom-first guide. Every entry here was observed on a 16 GiB Apple M4 running
TensorFold 1.3.7.

## Start here

Two commands tell you where you are:

```bash
python3 scripts/check_sensenova_tensors.py /path/to/SenseNova-Loop-9B-AWQ-tf
tensorfold info /path/to/SenseNova-Loop-9B-AWQ-tf
```

Healthy output:

```text
expected 925 actual 1262 missing 0 bad 0 extra 334
weights: 7.12 GiB (7641939687 bytes)
```

If `missing` or `bad` is non-zero, fix the checkpoint before touching the server. The
server's startup errors are less specific than the validator.

---

## `static YaRN (factor > 1) is supported ... without conflicting factors`

**Meaning:** the RoPE configuration disagrees with the declared maximum context.

Check:

```bash
python3 - <<'PY'
import json
t = json.load(open("/path/to/SenseNova-Loop-9B-AWQ/config.json"))["text_config"]
print(t["rope_parameters"])
print(t["max_position_embeddings"])
PY
```

For `factor: 2.0` and `original_max_position_embeddings: 262144`, the declared maximum
must be `524288`.

**Fix:** `python3 scripts/fix_sensenova_embed.py "$BASE_MODEL" --fix-yarn`, or edit
`text_config.max_position_embeddings` manually.

---

## `UnqualifiedQwenFormat`

**Meaning:** the engine found a quantized (`qweight`/`qzeros`/`scales`) text embedding.

Check:

```bash
python3 - <<'PY'
import json
idx = json.load(open("/path/to/model/model.safetensors.index.json"))["weight_map"]
for k in sorted(idx):
    if "embed_tokens" in k:
        print(k, "->", idx[k])
PY
```

Bad:

```text
model.language_model.embed_tokens.qweight -> model-00001.safetensors
model.language_model.embed_tokens.qzeros  -> model-00001.safetensors
model.language_model.embed_tokens.scales  -> model-00001.safetensors
```

Good:

```text
model.language_model.embed_tokens.weight -> model-00004.safetensors
```

**Fix:** run `scripts/fix_sensenova_embed.py`. This is not fixed by adding the module to
`modules_to_not_convert` alone; the packed tensors must actually be replaced by a BF16
weight tensor.

---

## `BadNativeTensor`

**Meaning:** one or more tensors differs in dtype or shape. The error does not say which.

**Fix:** run the validator. The most common case in this checkpoint is:

```text
MISMATCH expected model.language_model.norm.weight ('BF16', [4096]) got ('F32', [4096])
```

Convert the 65 RMSNorm tensors by rebuilding with `scripts/build_sensenova_tf.py`, or
run the validator against the `-tf` directory to confirm it is the right copy.

If the validator is clean but the server still reports `BadNativeTensor`, confirm the
server path: a stale path, symlink to the original directory, or a different checkpoint
is the usual cause.

---

## `0.0 GiB remains beside the weights and an 8 GiB margin`

**Meaning:** TensorFold's memory admission rejected the configuration. The model is fine;
the reserved margin is too large for a 16 GiB machine.

This is **not** fixed by:

- `TENSORFOLD_MEMORY_RESERVE_GIB` — no such knob exists in 1.3.7;
- `TF_Q27_KV_GROW` — unrelated;
- lowering context to 2048 — the 8 GiB margin is constant;
- `--parallel 1` alone — necessary but not sufficient.

The arithmetic on an M4 with `recommendedMaxWorkingSetSize ≈ 10.7 GiB`:

```
7.12 GiB (weights) + 8 GiB (margin) + 2.1 GiB (one 4096 stream) = 17.22 GiB
17.22 > 10.7  →  refusal
```

**Fix:** build TensorFold from source with the margin reduced to 1 GiB:

```bash
scripts/patch-tensorfold.sh /path/to/TensorFold-1.3.7
scripts/build-tensorfold-custom.sh /path/to/TensorFold-1.3.7 /path/to/zig
```

Then invoke the custom binary by absolute path. Do not replace the Homebrew binary.

---

## `connection refused`

**Meaning:** nothing is listening on the port. With TensorFold this usually means the
server **never started**, not that it crashed later.

Do not debug the HTTP client. Start the server in the foreground and read stderr. The
memory admission message appears there and the process exits.

Also check:

```bash
pgrep -fl 'tensorfold-native serve'
```

If a previous server is still running, it may hold the port; stop it explicitly before
starting a new one.

---

## Server runs, but output is multilingual token soup

Example:

```text
ieee太长ilent发出一条retkin近平ceci...花草_impl树人机髀...
```

**Meaning:** the model loads and executes, but the token embedding is wrong. In this
checkpoint that is almost always the nibble order.

- row-major embedding: `[0,4,8,12,16,20,24,28]`
- AWQ GEMM projections: `[0,16,4,20,8,24,12,28]`

If the embedding was dequantized with the second order, the values look statistically
reasonable and the text is garbage. Regenerate the embedding with the correct script and
rebuild the `-tf` directory.

Secondary causes worth ruling out:

- `q - z` performed in unsigned arithmetic and wrapping;
- BF16 rounding done by truncation instead of round-to-nearest-even;
- serving the old shard because the index still points at it.

---

## `missing Metal Toolchain`

Exact error:

```text
error: cannot execute tool 'metal' due to missing Metal Toolchain;
use: xcodebuild -downloadComponent MetalToolchain
```

**Fix:**

```bash
xcodebuild -downloadComponent MetalToolchain
```

Verify:

```bash
xcrun metal --version
```

The successful build in this project used Metal Toolchain 27B47 and
`Apple metal version 32023.922`.

---

## Wrong Zig version

TensorFold 1.3.7 expects Zig **0.17.0** (see `.zig-version`). Newer or older Zig can fail
with unrelated compile errors.

```bash
zig version
# 0.17.0
```

The build command used here:

```bash
zig build native -Dcpu=apple_m1
```

---

## `--no-drafts` seems required

Correct for this setup. The published checkpoint provides `mtp/` as a directory of
shards. TensorFold expects a single `mtp.safetensors` with a specific layout. Until that
conversion exists, keep `--no-drafts`.

Similarly, keep `--vision` off unless you have separately validated the vision tower and
its processor.

---

## Validation says `bad 65` after the rebuild

Check which directory the validator actually read. An early run in this project looked
like a failed conversion but was a shell quoting bug: the hard-coded path in the script
was not replaced, so it re-validated the original checkpoint.

Print the path:

```bash
python3 scripts/check_sensenova_tensors.py /path/to/SenseNova-Loop-9B-AWQ-tf
```

The script takes the path as an argument precisely to avoid this class of mistake.

---

## `extra 334` — is that a problem?

No, if `missing 0` and `bad 0`. The extras are mostly vision-tower tensors and
`model.language_model.loop_gate.logits`. The text-only execution path does not use them.

---

## Diagnostic collection

When reporting a problem, include:

```bash
uname -a
sw_vers
system_profiler SPHardwareDataType | grep -E 'Chip|Memory'
tensorfold --version
python3 scripts/check_sensenova_tensors.py "$MODEL"
tensorfold info "$MODEL"
```

and the first 50 lines of server stderr.
