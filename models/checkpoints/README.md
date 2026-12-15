# Local diffusion checkpoints

Put your downloaded, complete **Stable Diffusion 1.5 or SDXL single-file
`.safetensors` checkpoints** here (subdirectories are supported). RasterMoves
inspects tensor names and shapes without loading weights when opening or refreshing
the diffusion model selector. Compatible files appear as `local:<filename>`.

- **Generate / Edit:** four-channel base model checkpoints.
- **Repaint:** dedicated nine-channel inpainting checkpoints.
- **Not supported:** LoRA/adapters, standalone VAEs, partial checkpoints, SD2,
  arbitrary FLUX checkpoints, SD3, pickle-based `.ckpt` files, or symlinks. Architecture detection is
  preliminary; a file may still fail to load if it is incomplete or nonstandard.

**FLUX.1-dev Q5_K_S:** the exact published `flux1-dev-Q5_K_S.gguf` can be
placed directly in this folder (not in a subfolder). Select the built-in
`flux1-dev-q5-k-s` model in Generate/Edit or with `-m flux1-dev-q5-k-s`.
RasterMoves verifies the published size and SHA-256 and reuses the local file;
otherwise the pinned transformer downloads. The separate official text encoders,
VAE and configs must also be available. See [FLUX guide](../../docs/DIFFUSION.md#flux1-dev-gguf-q5_k_s-cuda).

**FLUX.1 Kontext-dev Q5_K_S:** the exact published QuantStack
`flux1-kontext-dev-Q5_K_S.gguf` can likewise be placed directly in this folder.
Choose `flux1-kontext-dev-q5-k-s` in Edit or use that `-m` ID. Its pinned size
and SHA-256 are verified independently of the ordinary FLUX Dev file. The official
Kontext auxiliary snapshot is required. See the [Kontext guide](../../docs/DIFFUSION.md#flux1-kontext-dev-gguf-q5_k_s-edit-only).

**Schnell and Klein:** exact published Q5_K_S GGUF files for Schnell and all
five Klein variants (4B, 9B, Base 4B, Base 9B, 9B KV) are accepted through their
built-in model IDs in Generate/Edit. See the [file names and model IDs](../../docs/DIFFUSION.md#schnell-and-klein-gguf-q5_k_s).
Only image-output models are offered. The Qwen text encoder is an auxiliary
component, not a separately selectable model. SHA-256 verification is mandatory.

In a project selected through the GUI, use that project's `models/checkpoints/`
folder. With the CLI, `--cache-dir` overrides the `models/` root:

```sh
rastermoves generate --checkpoint "my-model.safetensors" --prompt "A glass garden" -o garden.png
rastermoves --cache-dir ./models edit input.png --checkpoint "my-model.safetensors" --prompt "A snowy landscape" -o edited.png
rastermoves repaint input.png --mask mask.png --checkpoint "my-inpaint.safetensors" --prompt "A blue door" -o repainted.png
```

The local model weights are never replaced by a built-in model. Standard pinned
configuration/tokenizer files and, for SD1.5, its safety checker may be downloaded
if not already cached. `--offline` requires those dependencies to be cached.
Standalone checkpoints are hashed for provenance, but not authenticated against a
publisher manifest, so strict checksum mode rejects them. Only use checkpoints
from trusted sources and review their licence.

**This README is the only tracked file under `models/`.** All downloaded weights,
partial transfers, auxiliary files, caches and additional directories remain
ignored by Git, including anything else under `checkpoints/`.
