# Captioned datasets and LoRA training

The Training branch of the desktop workflow and the `rastermoves training` CLI
share the same dataset store and trainer. The first supported recipes are SD1.5
and SDXL UNet-attention LoRAs, including trusted four-channel local checkpoints
and separate nine-channel inpainting checkpoints. Generate and Edit share the
same base-model run; Repaint uses its own run with synthetic rectangular masks.
FLUX, Klein, Z-Image, SANA, other diffusion architectures and restoration models
need additional trainers AND inference adapter support. They must not be offered
as trainable just because the architecture supports fine-tuning elsewhere.
Full-weight fine-tuning and other methods are not implemented in this milestone.

## Dataset storage

```
RasterMoves/
  training/
    my-subject/
      dataset.json
      images/
        portrait-<unique-id>.png
        portrait-<unique-id>.png.txt
      runs/
        <run-id>/
          run.json
          captions.json
          training.log
          adapter.safetensors
```

Every imported source is copied byte-for-byte, never moved. A UTF-8 caption
adjacent to the original (`portrait.txt` or `portrait.png.txt`) is imported if
present; otherwise the caption is blank until reviewed. Every image must have a
nonempty caption before training. The editor shows each image and its caption;
write specific, accurate descriptions rather than filenames or generic tags.
Optional trigger phrases are included during training and written into adapter
metadata. Nothing automatically captions images or uploads them to an external
service. Dataset folders and their learned weights are ignored by Git. The base
models still use the normal `models/` cache. A selected project (or a CLI
`--cache-dir` pointing at its `models/` directory) determines the project root.

Each training attempt receives an independent run directory; completed runs are
never overwritten. Records include data fingerprints, exact base checkpoint
identity, options, logs and an adapter SHA-256. Failed or cancelled runs retain
logs but publish no usable weights. Editing a caption or source image invalidates
automatic selection of an old run. An exact previous run can still be requested
explicitly, provided its base identity and adapter checksum match. Keep backups
of private datasets; the run records do not duplicate every original image.

## Desktop

1. Choose **Training** from the initial chooser, then create/select a named dataset.
2. Import images and review their captions using the image preview. Optionally
   specify an activation phrase. Save captions or navigate to the next page.
3. Select SD1.5/SDXL or a compatible local checkpoint, workflow, rank, resolution,
   optimizer steps, learning rate, seed and CUDA compute precision. Click Train.
4. In Generate, Edit or Repaint, select any dataset in the LoRA step. An untrained
   or outdated dataset prompts for training and opens the same wizard, with model
   and dataset fixed. When training completes, return to the LoRA weight page;
   multiple datasets and independent ordinary adapters can be combined.

## CLI

```sh
rastermoves training create portraits --trigger myportrait
rastermoves training import portraits ./photos
rastermoves training show portraits
rastermoves training caption portraits <imported-filename> "A portrait in soft daylight, facing the camera"
rastermoves training run portraits -m sd15 --steps 600 --rank 8 --resolution 512
rastermoves generate -m sd15 --dataset portraits 0.8 --prompt "myportrait, standing in a garden" -o portrait.png
rastermoves edit input.png -m sd15 --dataset portraits 0.6 --prompt "myportrait, studio lighting" -o edited.png
rastermoves training run portraits -m sdxl --steps 600 --rank 8 --resolution 768
rastermoves training run portraits -m sd15 --mode repaint --steps 600
```

`training list`, `training show`, `training caption` and `training trigger` allow
inspection and editing. Run accepts `--checkpoint` relative to `models/checkpoints`,
`--offline` and device/precision settings. `--dataset NAME WEIGHT` can be repeated
with other datasets or existing `--lora` selections. Interactive CLI inference
asks before training a missing adapter with displayed defaults. Noninteractive
runs fail with instructions unless `--train-missing` explicitly authorises
training. The CLI `--lora training:NAME/RUN_ID WEIGHT` selects a specific prior run.
The GUI instead offers the latest matching completed run by default. A dataset
trained for one checkpoint cannot accidentally be applied to another. Training
adapters require Diffusers for inference; Auto chooses it when adapters are
selected. Publisher-only strict checksum mode does not accept local adapters.

## Training settings and constraints

CUDA and the existing `refine` extra (PyTorch, Diffusers, PEFT) are required.
The trainer freezes VAE/text encoders and stages their encoding separately on the
GPU. It trains only UNet attention LoRA parameters with AdamW, batch size one,
gradient checkpointing, mixed precision (BF16 preferred, FP16 loss scaling) and
noise-prediction loss, using the source model's DDPM configuration. Inpainting
uses fixed synthetic masks for each sample. Inputs are resized and centre-cropped
to the chosen square resolution; encoded tensors are kept in host RAM. The
trainer does not fine-tune text encoders or rewrite original weights. Start at
rank 8 and 512 pixels for 8 GB GPUs, 768 pixels for SDXL on larger GPUs. 600 steps
and LR 1e-4 are starting points, not guaranteed quality or VRAM bounds. Larger
datasets, resolution and rank increase memory requirements. For high-resolution
images consider curating crops that retain the relevant subject. There is no
automatic resuming of an interrupted optimizer run or automatic caption model in
this implementation. Local training adapter hashes are not sent to Civitai.

Synthetic dataset, model identity, cancellation and actual small Torch optimizer
tests exercise the implementation without downloads. Pretrained CUDA training,
real adapter loading with Diffusers/PEFT and VRAM measurements require separate
qualification on the target machine. No training or large model downloads occur
merely by installing the patch.
