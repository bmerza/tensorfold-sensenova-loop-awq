# TensorFold 1.3.7 + SenseNova-Loop-9B-AWQ pe Mac M4/16 GB — jurnal complet

Document scris pe 2026-11-28. Obiectivul a fost să rulez checkpointul local
`SenseNova-Loop-9B-AWQ` prin calea nativă Metal AWQ din TensorFold, fără conversie
MLX/GGUF.

---

## 1. Context și decizii inițiale

- Mașină: **Mac mini, Apple M4, 16 GB memorie unificată**, macOS **27.2.1**, backend **Metal**.
- TensorFold instalat prin Homebrew: **`tensorfold-native 1.3.7`**, binar la
  `/opt/homebrew/bin/tensorfold-native`.
- Checkpoint sursă: `/Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ`.
- Am verificat că familia `sensenova_loop` din 1.3.7 suportă `awq`, `bf16` și variantele
  MLX q4/q5/q6/q8.
- Utilizatorul a ales explicit **TensorFold nativ AWQ (recomandat)**, deci **nu** am
  folosit calea MLX/GGUF.
- Servirea inițială trebuia să fie conservatoare: context mic, **fără `--vision`**,
  **fără draft/MTP**.
- Am decis să servesc **direct directorul local**, nu `tensorfold pull`, pentru că
  modelul nu este în cache-ul Hugging Face.
- `TF_Q27_KV_GROW=2048` este o setare validă; **nu** a fost cauza erorilor.

---

## 2. Cronologia lucrărilor

### Pasul 0 — prima eroare raportată: YaRN

Comanda inițială (cu `TF_Q27_KV_GROW=2048`, `--context 8192`) eșua cu o eroare legată
de YaRN:

> `--rope-yarn / rope_parameters: static YaRN (factor > 1) is supported on looped
> SenseNova checkpoints without conflicting factors`

În `config.json`, `text_config.rope_parameters` avea:

- `rope_type: "yarn"`
- `factor: 2.0`
- `original_max_position_embeddings: 262144`
- `text_config.max_position_embeddings: 262144`

Pentru un factor 2.0, lungimea extinsă trebuie să fie `262144 × 2 = 524288`.
Am corectat doar `max_position_embeddings`.

### Pasul 1 — `UnqualifiedQwenFormat`

După corectarea YaRN, servirea a eșuat cu:

> `tensorfold: the native SenseNova engine cannot load .../SenseNova-Loop-9B-AWQ (UnqualifiedQwenFormat)`

Cauza, confirmată în sursa v1.3.7 (`zig/src/families/qwen27/widths.zig`):

```zig
if (ac.isQuantized("model.language_model.embed_tokens")) return error.UnqualifiedQwenFormat;
```

Cu alte cuvinte, TensorFold cere ca embeddingul text să **nu** fie cuantizat AWQ, ci
**BF16**. Rețeta oficială păstrează `model.language_model.embed_tokens` în
`modules_to_not_convert`; checkpointul publicat nu o făcea.

Am scris și rulat `fix_sensenova_embed.py` (secțiunea 5.1) care:

1. a citit `model.language_model.embed_tokens.qweight/.qzeros/.scales` din shardul 1;
2. a dequantizat layoutul **row-major INT4** (`bits=4`, `group_size=128`,
   `zero_point=true`). **Atenție:** prima variantă folosea shifts-urile interleaved
   ale AWQ GEMM (`[0,16,4,20,8,24,12,28]`) și era greșită; ordinea corectă pentru
   acest embedding este `[0,4,8,12,16,20,24,28]` (vedeți pasul 7);
3. a scris `model.language_model.embed_tokens.weight` **BF16**, forma `[248320, 4096]`,
   într-un shard nou `model-00004.safetensors`;
4. a scos cele 3 tensori cuantizați vechi din index și a adăugat noul tensor;
5. a adăugat `model.language_model.embed_tokens` la
   `quantization_config.modules_to_not_convert`.

Backup-uri create înainte de editare:

- `config.json.bak` — configurarea originală;
- `model.safetensors.index.json.bak` — indexul original.

### Pasul 2 — `BadNativeTensor`

Următoarea servire a eșuat cu:

> `tensorfold: the native SenseNova engine cannot load .../SenseNova-Loop-9B-AWQ (BadNativeTensor)`

Am scris `check_sensenova_tensors.py` (secțiunea 5.3) care compară numele, dtype-urile
și shape-urile așteptate de engine cu ce există în checkpoint. Rezultat:

```text
expected 925 actual 1262 missing 0 bad 65 extra 334
MISMATCH expected model.language_model.norm.weight ('BF16', [4096]) got ('F32', [4096])
MISMATCH expected model.language_model.layers.0.input_layernorm.weight ('BF16', [4096]) got ('F32', [4096])
...
```

Cele **65** de tensori RMSNorm erau `F32`, iar `checked()` din `loop.zig` cere `BF16`:

- `model.language_model.norm.weight` — 1 tensor;
- `input_layernorm.weight` — 32 de tensori;
- `post_attention_layernorm.weight` — 32 de tensori.

Ca să nu mai modific încă o dată directorul original, am creat un director nou,
corectat: `/Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ-tf`.

Am scris și rulat `build_sensenova_tf.py` (secțiunea 5.2). El:

- symlinkează toate fișierele nemodificate (config, tokenizer, preprocessor, `mtp/`, etc.)
  către directorul original;
- rescrie cele 4 sharde safetensors;
- convertește doar cei 65 de RMSNorm `F32 → BF16` (round-to-nearest-even prin
  `u32` + `0x7FFF + ((u >> 16) & 1)`, apoi `>> 16`);
- lasă toți ceilalți tensori byte-for-byte;
- rescrie `model.safetensors.index.json` cu noile offseturi și `total_size`.

Output-ul builderului:

```text
model-00001.safetensors 2138846912 bytes
model-00002.safetensors 2146456128 bytes
model-00003.safetensors 1301988064 bytes
model-00004.safetensors 2034237440 bytes
converted 65 norm tensors; new checkpoint at /Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ-tf
```

### Pasul 3 — validarea directorului `-tf`

Validatorul a fost redirectat către noul director. **Notă/greșeală de audit**: prima
comandă `sed` nu a înlocuit corect calea (în script era `BASE='...'`, cu ghilimele
simple), deci primul rezultat a arătat din nou `bad 65`. A doua comandă a folosit
ghilimele simple în pattern și a arătat rezultatul corect:

```text
expected 925 actual 1262 missing 0 bad 0 extra 334
EXTRA model.language_model.loop_gate.logits
EXTRA model.visual.merger.linear_fc1.bias
...
```

Cei 334 de tensori `extra` sunt în principal tensori vizuali și
`loop_gate.logits`; nu sunt folosiți de calea text-only pe care am configurat-o.

`tensorfold info` pentru directorul corectat:

```text
family: SenseNova Loop (sensenova_loop)
format: full precision
weights: 7.12 GiB (7641939687 bytes)
memory floor: 9.12 GiB (weights plus a 2.00 GiB runtime margin)
```

### Pasul 4 — blocajul de memorie (nu de model)

Am încercat servirea directorului `-tf`:

```bash
TF_Q27_KV_GROW=2048 tensorfold serve \
  /Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ-tf \
  --name sense-nova --context 8192 --no-thinking --no-drafts
```

A eșuat cu:

```text
tensorfold: --parallel 8 needs 8.4 GiB for its streams and 512-row prompt scratch at a 8192-token context; 0.0 GiB remains beside the weights and an 8 GiB margin: no wired-limit raise fits one stream and leaves 4 GiB of this Mac's 16.0 GiB of RAM to the system: lower --context
```

Am încercat apoi context mai mic și un singur stream:

```bash
TF_Q27_KV_GROW=2048 tensorfold serve \
  /Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ-tf \
  --name sense-nova --context 4096 --parallel 1 --no-thinking --no-drafts
```

Și:

```bash
TENSORFOLD_MEMORY_RESERVE_GIB=2 TF_Q27_KV_GROW=2048 tensorfold serve \
  /Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ-tf \
  --name sense-nova --context 4096 --parallel 1 --no-thinking --no-drafts
```

Toate au eșuat cu aceeași diagnosticare:

```text
tensorfold: --parallel 1 needs 2.1 GiB for its streams and 512-row prompt scratch at a 4096-token context; 0.0 GiB remains beside the weights and an 8 GiB margin: no wired-limit raise fits one stream and leaves 4 GiB of this Mac's 16.0 GiB of RAM to the system: lower --context
```

`TENSORFOLD_MEMORY_RESERVE_GIB=2` **nu** a schimbat nimic: marja de 8 GiB este
constantă în cod, nu o variabilă de mediu.

În consecință, cu binarul brew serverul **nu a pornit niciodată**, iar requesturile
de test către `http://127.0.0.1:8080/v1/models` și `/v1/chat/completions` au întors
doar `connection refused`. Situația s-a schimbat abia după build-ul custom (pasul 6).

### Pasul 5 — investigarea admiterii memoriei

Am descărcat sursa exactă v1.3.7 și am găsit mesajul în:

```text
tfsrc/TensorFold-1.3.7/zig/src/families/qwen27/prompt_memory.zig
tfsrc/TensorFold-1.3.7/zig/src/qwen27_memory_test.zig
```

Fragment relevant:

```zig
pub const margin: usize = 8 << 30;
/// RAM a suggested wired limit leaves outside the GPU for macOS and other processes.
const floor: usize = 4 << 30;

pub fn room(real: usize, used: usize, cap: ?[]const u8) !usize {
    return (try workingSet(real, cap)) -| used -| margin;
}

pub fn wiredRaise(used: usize, need: usize, ram: usize) ?usize {
    const total = used +| need +| margin;
    const mb = std.math.divCeil(usize, total, 1 << 20) catch unreachable;
    return if (mb *| (1 << 20) <= ram -| floor) mb else null;
}
```

Pe acest Mac, `recommendedMaxWorkingSetSize` raportat de Metal este ~10,7 GiB. Cu
~7,12 GiB greutăți și 8 GiB marjă fixă, nu rămâne loc nici măcar pentru un stream la
4096 tokeni. Math-ul este: `7.12 + 8 + 2.1 > 10.7`, deci `null` → refuz.

`--context 2048` nu a mai fost încercat pentru că, la această marjă, nici măcar un
stream de 4096 nu încape; problema nu se rezolvă doar din CLI.

Am întrebat utilizatorul cum vrea să continuăm, iar răspunsul a fost:
**„Build custom cu marjă 1 GiB (recomandat)”**, cu păstrarea binarului brew original
ca backup.

### Pasul 6 — build custom (în lucru la scrierea documentului)

Am descărcat Zig 0.17.0 exact (versiunea din `.zig-version`):

```bash
cd /private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode
curl -fL --retry 3 -o zig-0.17.0.tar.xz \
  https://ziglang.org/download/0.17.0/zig-aarch64-macos-0.17.0.tar.xz
tar -xf zig-0.17.0.tar.xz
./zig-aarch64-macos-0.17.0/zig version
```

Am patchuit o singură linie în sursa v1.3.7:

```diff
--- a/zig/src/families/qwen27/prompt_memory.zig
+++ b/zig/src/families/qwen27/prompt_memory.zig
@@ -5,7 +5,7 @@
-pub const margin: usize = 8 << 30;
+pub const margin: usize = 1 << 30;
```

Comanda de build:

```bash
cd /private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/tfsrc/TensorFold-1.3.7
/private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/zig-aarch64-macos-0.17.0/zig \
  build native -Dcpu=apple_m1
```

Primul build a eșuat nu din cauza patch-ului, ci pentru că lipsea Metal Toolchain:

```text
error: cannot execute tool 'metal' due to missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain
```

Am pornit instalarea în fundal:

```bash
xcodebuild -downloadComponent MetalToolchain
```

Descărcarea s-a finalizat cu succes:

```text
Done downloading: Metal Toolchain 27B47.
```

Verificare după instalare:

```text
Apple metal version 32023.922 (metalfe-32023.922.4)
Target: air64-apple-darwin27.2.0
```

Am reluat build-ul în fundal (shell ID `sh_2244d9cc10014zpiA6oM2xWjzJ`, PID `23839`),
cu logul în
`/private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/tfbuild2.log`.
Build-ul s-a finalizat **fără erori**.

Binarul rezultat:

```text
/private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/tfsrc/TensorFold-1.3.7/zig-out/native/bin/tensorfold-native
```

- dimensiune: 23 MB;
- versiune: `tensorfold-native 1.3.7`;
- `cmp` față de `/opt/homebrew/bin/tensorfold-native` → diferit (cod 1), deci patch-ul
  este în binarul custom, iar cel brew rămâne intact.

Am pornit servirea cu acest binar, nu cu wrapperul care ar alege binarul din `PATH`:

```bash
TF_Q27_KV_GROW=2048 \
  /private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/tfsrc/TensorFold-1.3.7/zig-out/native/bin/tensorfold-native \
  serve /Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ-tf \
  --name sense-nova --context 4096 --parallel 1 --no-thinking --no-drafts \
  > /private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/tensorfold-sensenova-custom.log 2>&1
```

Log de servire custom:
`/private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/tensorfold-sensenova-custom.log`.

### Pasul 7 — ieșire nonsense: ordinea greșită a nibble-urilor embeddingului

După ce serverul a pornit, `/v1/models` răspundea corect, dar generarea era nonsense:

```json
{"content":"ieee太长ilent发出一条retkin近平cecitutlíaut花草_impl树人机髀igasxitokinQualifiedNameekylllund返过icipants...","finish_reason":"length"}
```

Am verificat mai întâi că nu mai există underflow în `q - z` (scăderile fuseseră
deja corectate cu `int16`) și că normele sunt BF16. Statisticile embeddingului
păreau plauzibile, deci cauza era ordinea datelor, nu scala.

Cauza reală: embeddingul din acest checkpoint **nu** folosește ordinea interleaved
AutoAWQ GEMM (`[0,16,4,20,8,24,12,28]`) folosită de proiecțiile normale. LightLLM
îl citește cu kernelul `int4_embedding_kernel`, care folosește shifturi simple
`((dims % 8) * 4)`, deci `[0,4,8,12,16,20,24,28]`; același kernel decompressă
`qzeros` tot cu shifturi simple. În testul lor de referință, embeddingul dens este:

```python
value = (quantized - zero) * scale
```

fără permutarea `inverse = [0,4,1,5,2,6,3,7]` folosită separat pentru `lm_head`.

Am corectat `SHIFTS` în script, am regenerat shardul și directorul `-tf`, am oprit
serverul vechi (PID `24919`) și l-am repornit (PID `25046`).

Rezultat după corectare:

```json
{"content":"To find the sum of 17 and 25, follow these steps:\n\n1. Add the units digits: \\(7 + 5 = 12\\). Write down the 2 and carry over the 1.\n2. Add the tens digits along with the carried-over 1: \\(","finish_reason":"length"}
```

Și cu un prompt mai scurt, răspuns complet:

```json
{"content":"42","finish_reason":"stop","usage":{"prompt_tokens":25,"completion_tokens":3,"total_tokens":28},"tensorfold":{"token_sha":"93def17bbf14","tokens_per_second":12.865990550714766,"prefill_seconds":0.882413667}}
```

---

## 3. Modificări exacte pe disc

### 3.1. `/Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ/config.json`

Diff față de `config.json.bak`:

```diff
@@ -81,7 +81,7 @@
     "linear_num_value_heads": 32,
     "linear_value_head_dim": 128,
     "mamba_ssm_dtype": "float32",
-    "max_position_embeddings": 262144,
+    "max_position_embeddings": 524288,
@@ -144,7 +144,8 @@
       "in_proj_a",
       "in_proj_b",
       "mhc_attn",
-      "mhc_ffn"
+      "mhc_ffn",
+      "model.language_model.embed_tokens"
     ],
```

De ce: YaRN cu `factor = 2.0` cere context extins de `2 × 262144`; embeddingul trebuie
exclus din cuantizare pentru ca engineul nativ să îl accepte.

### 3.2. `/Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ/model.safetensors.index.json`

- Șterse: `model.language_model.embed_tokens.qweight`, `.qzeros`, `.scales`.
- Adăugat: `model.language_model.embed_tokens.weight` → `model-00004.safetensors`.
- `metadata.total_size` recalculat din dimensiunea datelor tuturor shardelor.
- Backup original: `model.safetensors.index.json.bak`.

### 3.3. `/Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ/model-00004.safetensors`

Shard nou cu un singur tensor: `model.language_model.embed_tokens.weight`, `BF16`,
shape `[248320, 4096]`, **2.034.237.440 bytes de date** (fișier ~2.034.237.568 bytes cu
header). Valorile sunt reconstructia row-major INT4 cu shifturi simple
`[0,4,8,12,16,20,24,28]`, `(q - z) * scale`, rotunjite la BF16 — nu cu shifturile
interleaved ale AWQ GEMM.

### 3.4. `/Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ-tf/`

Director nou, nu o suprascriere a originalului:

- fișiere nemodificate (config, tokenizer, `mtp/`, README etc.) → **symlink-uri** către
  directorul original;
- `model-00001..00004.safetensors` → fișiere reale, rescrise;
- 65 de norme convertite `F32 → BF16`;
- `model.safetensors.index.json` propriu, cu același `weight_map`, dar cu dtype/offseturi
  actualizate.

### 3.5. Sursa TensorFold (doar în temp, nu în Homebrew)

`zig/src/families/qwen27/prompt_memory.zig`: `margin` de la `8 << 30` la `1 << 30`.
Binarul instalat prin brew, `/opt/homebrew/bin/tensorfold-native`, **nu a fost modificat**.

---

## 4. Comenzi utile de verificare

```bash
# validare tensori împotriva așteptărilor engine-ului
python3 /private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/check_tf.py

# info model
tensorfold info /Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ-tf

# binarul custom (binarul brew rămâne intact)
TF_Q27_KV_GROW=2048 \
  /private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/tfsrc/TensorFold-1.3.7/zig-out/native/bin/tensorfold-native \
  serve /Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ-tf \
  --name sense-nova --context 4096 --parallel 1 --no-thinking --no-drafts

# test OpenAI-compatible
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sense-nova","messages":[{"role":"user","content":"What is 17 plus 25? Answer briefly."}],"max_tokens":160,"temperature":0}'
```

---

## 5. Scripturi folosite (text complet)

### 5.1. `fix_sensenova_embed.py`

Locație:
`/private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/fix_sensenova_embed.py`

```python
#!/usr/bin/env python3
"""Dequantize the published SenseNova-Loop-9B-AWQ embedding to BF16.

TensorFold's native Metal AWQ lane requires `model.language_model.embed_tokens.weight`
in BF16 (the recipe's AWQ export keeps it in modules_to_not_convert). The published
checkpoint stores it as row-major INT4 qweight/qzeros/scales.  Unlike AWQ GEMM
projections, this row-major embedding uses plain nibble order [0,4,8,...,28]
(LightLLM's `int4_embedding_kernel`); using the interleaved AWQ shifts here
produces coherent-looking but wrong embedding rows and gibberish output.
"""
import json
import os
import struct

BASE = "/Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ"
SHARD = "model-00001.safetensors"
NEW_SHARD = "model-00004.safetensors"
EMBED = "model.language_model.embed_tokens"
# Plain row-major INT4 nibble order, per LightLLM/LoopINT4EmbeddingWeight.
SHIFTS = [0, 4, 8, 12, 16, 20, 24, 28]
GROUP = 128
ROWS, HIDDEN = 248320, 4096
CHUNK = 4096


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def read_tensor(h, base_off, f, name):
    t = h[name]
    start, end = t["data_offsets"]
    f.seek(base_off + start)
    return f.read(end - start)


def f32_to_bf16(a):
    u = a.view("<u4")
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype("<u2")


def main():
    import numpy as np

    idx_path = os.path.join(BASE, "model.safetensors.index.json")
    idx = json.load(open(idx_path))
    if not os.path.exists(idx_path + ".bak"):
        with open(idx_path + ".bak", "w") as backup:
            json.dump(idx, backup, indent=2)
    h, data_off = header(os.path.join(BASE, SHARD))
    f = open(os.path.join(BASE, SHARD), "rb")

    qw_buf = read_tensor(h, data_off, f, EMBED + ".qweight")
    qz_buf = read_tensor(h, data_off, f, EMBED + ".qzeros")
    sc_buf = read_tensor(h, data_off, f, EMBED + ".scales")
    f.close()

    qw = np.frombuffer(qw_buf, dtype="<u4").reshape(ROWS, HIDDEN // 8)
    qz = np.frombuffer(qz_buf, dtype="<u4").reshape(ROWS, HIDDEN // GROUP // 8)
    sc = np.frombuffer(sc_buf, dtype="<f2").reshape(ROWS, HIDDEN // GROUP)
    assert qw.shape == (ROWS, 512) and qz.shape == (ROWS, 4) and sc.shape == (ROWS, 32)

    shifts = np.array(SHIFTS, dtype=np.uint32)
    out_path = os.path.join(BASE, NEW_SHARD)
    total_bytes = ROWS * HIDDEN * 2
    out_hdr = json.dumps({
        EMBED + ".weight": {"dtype": "BF16", "shape": [ROWS, HIDDEN], "data_offsets": [0, total_bytes]}
    }, separators=(",", ":")).encode()
    out_hdr += b" " * ((-len(out_hdr)) % 8)

    with open(out_path, "wb") as out:
        out.write(struct.pack("<Q", len(out_hdr)))
        out.write(out_hdr)
        done = 0
        for start in range(0, ROWS, CHUNK):
            stop = min(start + CHUNK, ROWS)
            rows = stop - start
            # [rows, 512, 8] -> [rows, 4096] with column c = w*8 + j
            q = (((qw[start:stop, :, None] >> shifts[None, None, :]) & 0xF)
                 .astype(np.int16)).reshape(rows, HIDDEN)
            z = (((qz[start:stop, :, None] >> shifts[None, None, :]) & 0xF)
                 .astype(np.int16)).reshape(rows, HIDDEN // GROUP)
            s = sc[start:stop].astype(np.float32)
            groups = np.arange(HIDDEN) // GROUP
            w = (q - z[:, groups]) * s[:, groups]
            out.write(f32_to_bf16(w.astype(np.float32)).tobytes())
            done += rows
            print(f"  {done}/{ROWS} rows", flush=True)
        assert out.tell() == 8 + len(out_hdr) + total_bytes

    # Remove the old AWQ embedding tensors from the index: they are superseded.
    for suffix in (".qweight", ".qzeros", ".scales"):
        idx["weight_map"].pop(EMBED + suffix, None)
    idx["weight_map"][EMBED + ".weight"] = NEW_SHARD
    idx["metadata"]["total_size"] = sum(
        os.path.getsize(os.path.join(BASE, s)) - 8 - struct.unpack("<Q", open(os.path.join(BASE, s), "rb").read(8))[0]
        for s in set(idx["weight_map"].values())
    )
    with open(idx_path, "w") as out:
        json.dump(idx, out, indent=2)
        out.write("\n")

    cfg_path = os.path.join(BASE, "config.json")
    cfg = json.load(open(cfg_path))
    skip = cfg["quantization_config"]["modules_to_not_convert"]
    if "model.language_model.embed_tokens" not in skip:
        skip.append("model.language_model.embed_tokens")
    with open(cfg_path, "w") as out:
        json.dump(cfg, out, indent=2)
        out.write("\n")
    print("done: new shard", NEW_SHARD, "size", os.path.getsize(out_path))


if __name__ == "__main__":
    main()
```

> Notă: aceasta este versiunea **corectată** după pasul 7. Versiunea inițială folosea
> `SHIFTS = [0,16,4,20,8,24,12,28]` și scăderea pe `uint32`; ambele au fost corectate.
> Scriptul a fost rulat din nou, apoi `build_sensenova_tf.py` a fost rulat din nou.

### 5.2. `build_sensenova_tf.py`

Locație:
`/private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/build_sensenova_tf.py`

```python
#!/usr/bin/env python3
"""Build a TensorFold-compatible copy of the SenseNova AWQ checkpoint.

Changes vs the published checkpoint:
  * RMSNorm weights FP32 -> BF16 (TensorFold's checked() requires BF16)
  * embedding dequantized to BF16 (already built as model-00004.safetensors)
Everything else is copied byte for byte into new shards.
"""
import json, os, shutil, struct

SRC = "/Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ"
DST = "/Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ-tf"
SHARDS = ["model-00001.safetensors", "model-00002.safetensors",
          "model-00003.safetensors", "model-00004.safetensors"]


def f32_to_bf16_bytes(raw):
    import numpy as np
    a = np.frombuffer(raw, dtype="<f4")
    u = a.view("<u4")
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype("<u2").tobytes()


def convert(name, dtype, raw):
    if dtype == "F32" and (name.endswith(".input_layernorm.weight")
                           or name.endswith(".post_attention_layernorm.weight")
                           or name == "model.language_model.norm.weight"):
        return "BF16", f32_to_bf16_bytes(raw)
    return dtype, raw


def main():
    os.makedirs(DST, exist_ok=True)
    for entry in os.listdir(SRC):
        p = os.path.join(SRC, entry)
        if entry in SHARDS or entry == "model.safetensors.index.json":
            continue
        dst = os.path.join(DST, entry)
        if os.path.lexists(dst):
            if os.path.isdir(dst) and not os.path.islink(dst):
                shutil.rmtree(dst)
            else:
                os.unlink(dst)
        os.symlink(p, dst)

    idx = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))
    new_map = {}
    data_total = 0
    nconv = 0
    for shard in SHARDS:
        with open(os.path.join(SRC, shard), "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            f.seek(8 + hlen)
            body = f.read()
        out_hdr = {}
        parts = []
        off = 0
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            dtype, raw = convert(name, meta["dtype"], body[s:e])
            if dtype != meta["dtype"]:
                nconv += 1
            pad = (-off) % 16
            if pad:
                parts.append(b"\0" * pad)
                off += pad
            out_hdr[name] = {"dtype": dtype, "shape": meta["shape"],
                             "data_offsets": [off, off + len(raw)]}
            parts.append(raw)
            off += len(raw)
            new_map[name] = shard
        data = b"".join(parts)
        h = json.dumps(out_hdr, separators=(",", ":")).encode()
        h += b" " * ((-len(h)) % 8)
        with open(os.path.join(DST, shard), "wb") as out:
            out.write(struct.pack("<Q", len(h)))
            out.write(h)
            out.write(data)
        data_total += len(data)
        print(shard, len(data), "bytes", flush=True)

    idx["weight_map"] = new_map
    idx["metadata"]["total_size"] = data_total
    with open(os.path.join(DST, "model.safetensors.index.json"), "w") as out:
        json.dump(idx, out, indent=2)
        out.write("\n")
    print("converted", nconv, "norm tensors; new checkpoint at", DST)


if __name__ == "__main__":
    main()
```

> Notă: în timpul lucrului am simplificat o expresie provizorie, greșită, pentru
> `metadata.total_size` într-un singur `data_total` acumulat corect din `len(data)`.
> Versiunea de mai sus este cea care a fost rulat.

### 5.3. `check_sensenova_tensors.py`

Locație:
`/private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/check_sensenova_tensors.py`

Pentru directorul `-tf` am generat `check_tf.py` prin:

```bash
sed "s#SenseNova-Loop-9B-AWQ'#SenseNova-Loop-9B-AWQ-tf'#" \
  /private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/check_sensenova_tensors.py \
  > /private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/check_tf.py
```

Textul scriptului de bază:

```python
#!/usr/bin/env python3
import json, struct, os
BASE='/Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ'
idx=json.load(open(BASE+'/model.safetensors.index.json'))
cfg=json.load(open(BASE+'/config.json'))
t=cfg['text_config']
H=t['hidden_size']; I=t['intermediate_size']; V=t['vocab_size']
HD=t['head_dim']; NH=t['num_attention_heads']; NKV=t['num_key_value_heads']
KH=t['linear_num_key_heads']; VH=t['linear_num_value_heads']; DK=t['linear_key_head_dim']; DV=t['linear_value_head_dim']
QD=2*NH*HD; KD=NKV*HD; GD=2*KH*DK+VH*DV; VD=VH*DV
skip=cfg['quantization_config']['modules_to_not_convert']

def quantized(name):
    for s in skip:
        if name==s or name.startswith(s+'.') or name.endswith('.'+s) or ('.'+s+'.') in name: return False
    return True

def add(expect,name,n,k):
    if quantized(name):
        expect[name+'.qweight']=('I32',[k,n//8])
        expect[name+'.qzeros']=('I32',[k//128,n//8])
        expect[name+'.scales']=('F16',[k//128,n])
    else:
        expect[name+'.weight']=('BF16',[n,k])

expect={}
E={}
add(E,'model.language_model.embed_tokens',V,H)
add(E,'lm_head',V,H)
E['model.language_model.norm.weight']=('BF16',[H])
for i,typ in enumerate(t['layer_types']):
    p=f'model.language_model.layers.{i}.'
    E[p+'input_layernorm.weight']=('BF16',[H])
    E[p+'post_attention_layernorm.weight']=('BF16',[H])
    add(E,p+'mlp.gate_proj',I,H); add(E,p+'mlp.up_proj',I,H); add(E,p+'mlp.down_proj',H,I)
    if typ=='linear_attention':
        add(E,p+'linear_attn.in_proj_qkv',GD,H); add(E,p+'linear_attn.in_proj_z',VD,H)
        add(E,p+'linear_attn.in_proj_b',VH,H); add(E,p+'linear_attn.in_proj_a',VH,H)
        add(E,p+'linear_attn.out_proj',H,VD)
        E[p+'linear_attn.conv1d.weight']=('BF16',[GD,1,t['linear_conv_kernel_dim']])
        E[p+'linear_attn.A_log']=('F32',[VH])
        E[p+'linear_attn.dt_bias']=('F32',[VH])
        E[p+'linear_attn.norm.weight']=('BF16',[DV])
    else:
        add(E,p+'self_attn.q_proj',QD,H)
        if i+1<32:
            add(E,p+'self_attn.k_proj',KD,H); add(E,p+'self_attn.v_proj',KD,H)
        else:
            add(E,p+'self_attn.k_proj',KD,H); add(E,p+'self_attn.v_proj',KD,H)
        add(E,p+'self_attn.o_proj',H,NH*HD)
        E[p+'self_attn.q_norm.weight']=('BF16',[HD]); E[p+'self_attn.k_norm.weight']=('BF16',[HD])
    if 4 <= i < 28:
        E[p+'mhc_attn.weight']=('F32',[8,2*H]); E[p+'mhc_attn.bias']=('F32',[8])
        E[p+'mhc_ffn.weight']=('F32',[8,2*H]); E[p+'mhc_ffn.bias']=('F32',[8])

actual={}
for sh in sorted(set(idx['weight_map'].values())):
    with open(BASE+'/'+sh,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; hdr=json.loads(f.read(n))
    for k,v in hdr.items():
        if k=='__metadata__': continue
        actual[k]=(v['dtype'],v['shape'])

missing=[(k,v) for k,v in E.items() if k not in actual]
extra=[k for k in actual if k not in E and k not in ('model.language_model.embed_tokens.qweight','model.language_model.embed_tokens.qzeros','model.language_model.embed_tokens.scales')]
bad=[]
for k,v in E.items():
    if k in actual and actual[k]!=v: bad.append((k,v,actual[k]))
print('expected',len(E),'actual',len(actual),'missing',len(missing),'bad',len(bad),'extra',len(extra))
for x in missing[:20]: print('MISSING',x)
for x in bad[:30]: print('MISMATCH expected',x[0],x[1],'got',x[2])
for x in extra[:20]: print('EXTRA',x)
```

---

## 6. Referințe consultate

- `https://raw.githubusercontent.com/ashhart/TensorFold/v1.3.7/docs/recipes/sensenova-loop-9b.md`
  — confirmă că exportul AWQ trebuie să păstreze `embed_tokens` în BF16 prin
  `modules_to_not_convert`.
- `https://raw.githubusercontent.com/ashhart/TensorFold/v1.3.7/zig/src/families/qwen27/widths.zig`
  — condiția exactă `UnqualifiedQwenFormat`.
- `https://raw.githubusercontent.com/ashhart/TensorFold/v1.3.7/zig/src/families/qwen27/loop.zig`
  — tensorii așteptați și cerința BF16 prin `checked()`.
- `https://raw.githubusercontent.com/jayleaton/sensenova-loop9b-tensorfold/main/README.md`
  — Plan B (MLX 4-bit validat pentru 16 GB), **nefolosit** conform alegerii utilizatorului.
- `https://github.com/ModelTC/LightLLM/pull/1747` — PR-ul care adaugă suport pentru
  embeddingul AWQHF row-major. Fișierul `lightllm/models/sensenova_loop/triton_kernel/awq.py`
  arată shifturile simple `((dims % 8) * 4)` și formula `(q - z) * scale`, iar testul
  `unit_tests/models/sensenova_loop/test_awq.py` confirmă că aceasta este calea corectă
  pentru embedding (cu permutare doar la `lm_head`).
- Sursa locală descărcată:
  `/private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/tfsrc/TensorFold-1.3.7`.
- Log de build eșuat:
  `/private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/tfbuild.log`.
- Log de servire inițial (refuz de memorie):
  `/private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/tensorfold-sensenova.log`.
- Log de servire custom (funcțional):
  `/private/var/folders/hq/hys22s2x24g025ngv2hgdvm00000gn/T/opencode/tensorfold-sensenova-custom.log`.

---

## 7. Stare curentă și următori pași

**Stare finală — funcțional:**

- checkpointul corectat există și trece validatorul:
  `expected 925 actual 1262 missing 0 bad 0 extra 334`;
- serverul rulează cu binarul custom (shell ID `sh_2245c806e001sfYSgCo9i3esHy`,
  PID `25046`), după repornirea de la pasul 7;
- `/v1/models` returnează modelul `sense-nova`;
- `/v1/chat/completions` răspunde coerent:
  - prompt `What is 17 plus 25?` → explicație pas cu pas, `token_sha` `86fe71f97d2c`;
  - prompt `What is 17 plus 25? Answer briefly.` → **`42`**, `finish_reason: stop`,
    `token_sha` `93def17bbf14`, ~12.87 tok/s;
- binarul brew original este nemodificat;
- sursa v1.3.7 are patch-ul de marjă `1 << 30`;
- Metal Toolchain 27B47 este instalat și verificat;
- build-ul custom cu marjă redusă a reușit (log `tfbuild2.log`).

**Următori pași / recomandări:**

1. Se poate rămâne cu acest binar separat; nu este nevoie să înlocuiesc instalarea
   Homebrew.
2. Dacă vrei ca patch-ul să fie persistent, copiază binarul custom într-o locație
   stabilă (de exemplu sub `~/bin`) și folosește calea explicită în scriptul de pornire.
3. Nu activa `--vision` și nici drafturile MTP fără o conversie separată a fișierelor
   `mtp/`.

**Nu trebuie făcut:**

- nu suprascriu `config.json.bak` sau `model.safetensors.index.json.bak`;
- nu reiau `tensorfold pull`;
- nu activez `--vision` sau drafturile MTP (`mtp/` are alt layout decât cel așteptat
  de `mtp.safetensors`).
