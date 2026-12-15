"""Training commands and explicit CLI train-if-missing selection."""
from __future__ import annotations

from pathlib import Path
import json
import sys

from .errors import UpscaleError
from .lora import LoraSelection
from .training import (TRAINABLE, TrainingOptions, create_dataset, dataset_dir, datasets, import_images,
                       ready_adapter, samples, set_caption, set_trigger, train_dataset, training_runs, resume_dataset, continue_dataset,
                       IMAGE_SUFFIXES, VIDEO_SUFFIXES)


def add_arguments(commands):
    p = commands.add_parser("training", help="Create captioned datasets and train model-specific LoRAs.")
    sub = p.add_subparsers(dest="training_command", required=True)
    sub.add_parser("list", help="List project-local datasets and caption coverage.")
    create = sub.add_parser("create", help="Create training/NAME.")
    create.add_argument("name")
    create.add_argument("--trigger", default="", help="Optional activation phrase, prefixed to each caption during training.")
    imp = sub.add_parser("import", help="Copy images, video clips and adjacent UTF-8 .txt captions into a dataset.")
    imp.add_argument("name")
    imp.add_argument("paths", type=Path, nargs="+")
    show = sub.add_parser("show", help="List imported image filenames and captions.")
    show.add_argument("name")
    caption = sub.add_parser("caption", help="Write or correct a caption for an imported image.")
    caption.add_argument("name")
    caption.add_argument("image", help="Filename from training show.")
    caption.add_argument("caption")
    trigger = sub.add_parser("trigger", help="Set the dataset activation phrase (invalidates old automatic selections).")
    trigger.add_argument("name")
    trigger.add_argument("phrase")
    train = sub.add_parser("run", help="Train an SD, FLUX, SANA, Z-Image, PixArt or video LoRA; retain output inside the dataset.")
    train.add_argument("name")
    train.add_argument("-m", "--model", choices=TRAINABLE)
    train.add_argument("--checkpoint", help="Relative local SD checkpoint in models/checkpoints.")
    train.add_argument("--mode", choices=["generate", "edit", "repaint"], default="generate")
    train.add_argument("--steps", type=int, default=600)
    train.add_argument("--gradient-accumulation", "--effective-batch-size", type=int, default=1,
                       help="Samples accumulated per optimizer update (1–64); physical batch is one.")
    train.add_argument("--rank", type=int, default=8)
    train.add_argument("--resolution", type=int)
    train.add_argument("--video-frames", type=int, help="Frames sampled from real clips (default 9); still images use one frame.")
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--lr-schedule", choices=("constant", "linear", "cosine"), default="constant")
    train.add_argument("--warmup-steps", type=int, default=0, help="Successful optimizer updates in linear warmup.")
    train.add_argument("--min-lr-ratio", type=float, default=0.1, help="Final decay rate as a fraction of base LR (0–1).")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", default="cuda")
    train.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    train.add_argument("--training-offload", choices=("auto", "none", "linear"), default="auto",
                       help="Frozen-weight training placement for SANA/Z-Image/PixArt/SD3.5/SDXL Lightning/FLUX GGUF and video models (default: auto).")
    train.add_argument("--checkpoint-every", type=int, default=25,
                       help="Save recovery state every N successful optimizer steps (0 disables recovery).")
    train.add_argument("--preview-every", type=int, default=0,
                       help="Generate fixed-seed validation samples every N steps and at completion (0 disables).")
    train.add_argument("--preview-prompt", help="Fixed validation prompt; defaults to the first caption with trigger.")
    train.add_argument("--encoded-cache", choices=("reuse", "refresh", "off"), default="reuse",
                       help="Reuse dataset-local encoded samples, rebuild them, or disable shared caching.")
    train.add_argument("--offline", action="store_true")
    runs = sub.add_parser("runs", help="List training runs and recoverable optimizer checkpoints.")
    runs.add_argument("name")
    resume = sub.add_parser("resume", help="Resume an interrupted run with its original options.")
    resume.add_argument("name")
    resume.add_argument("run_id")
    resume.add_argument("--offline", action="store_true")
    cont = sub.add_parser("continue", help="Train a new stage initialized from a completed dataset adapter.")
    cont.add_argument("name")
    cont.add_argument("run_id")
    cont.add_argument("--steps", type=int, required=True, help="Additional optimizer steps in the new run.")
    cont.add_argument("--gradient-accumulation", "--effective-batch-size", type=int,
                      help="Override the inherited effective batch size for the new stage (1–64).")
    cont.add_argument("--learning-rate", type=float, help="Override the parent learning rate for this stage.")
    cont.add_argument("--lr-schedule", choices=("constant", "linear", "cosine"), help="Override the inherited schedule.")
    cont.add_argument("--warmup-steps", type=int, help="Override the inherited warmup for the new stage.")
    cont.add_argument("--min-lr-ratio", type=float, help="Override the inherited final decay ratio.")
    cont.add_argument("--checkpoint-every", type=int, help="Override the parent recovery interval (0 disables recovery).")
    cont.add_argument("--preview-every", type=int, default=0, help="Validation preview interval for the new stage.")
    cont.add_argument("--preview-prompt", help="Fixed validation prompt for the new stage.")
    cont.add_argument("--encoded-cache", choices=("reuse", "refresh", "off"), default="reuse",
                      help="Shared encoded data policy for the new stage.")
    cont.add_argument("--offline", action="store_true")
    cache_info = sub.add_parser("cache-info", help="List disposable dataset-local encoded caches and sizes.")
    cache_info.add_argument("name")
    cache_clear = sub.add_parser("cache-clear", help="Remove shared encoded caches (not recovery or adapter files).")
    cache_clear.add_argument("name")


def _progress(percent, message):
    prefix = f"[{percent:5.1f}%] " if percent is not None else ""
    print(prefix + message, file=sys.stderr, flush=True)


def run_command(args):
    command, cache = args.training_command, args.cache_dir
    if command == "list":
        print(json.dumps([{"dataset": name, "images": sum(s.path.suffix.lower() in IMAGE_SUFFIXES for s in items),
                           "videos": sum(s.path.suffix.lower() in VIDEO_SUFFIXES for s in items),
                           "captioned": sum(bool(s.caption) for s in items)}
                          for name in datasets(cache) for items in [samples(dataset_dir(name, cache), include_video=True)]], indent=2))
    elif command == "create":
        print(create_dataset(args.name, cache, trigger=args.trigger))
    elif command == "import":
        files = []
        for path in args.paths:
            if path.is_dir():
                files.extend(p for p in sorted(path.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES | VIDEO_SUFFIXES)
            else:
                files.append(path)
        if not files:
            raise UpscaleError("No training images or video clips found.")
        print(json.dumps(import_images(args.name, files, cache), indent=2))
    elif command == "show":
        print(json.dumps([{"image": s.path.name, "caption": s.caption} for s in samples(dataset_dir(args.name, cache), include_video=True)], indent=2))
    elif command == "caption":
        set_caption(args.name, args.image, args.caption, cache)
    elif command == "trigger":
        set_trigger(args.name, args.phrase, cache)
    elif command in {"cache-info", "cache-clear"}:
        from .training import _lock
        from . import training_cache
        folder = dataset_dir(args.name, cache)
        with _lock(folder):
            if command == "cache-info":
                print(json.dumps(training_cache.cache_info(folder), indent=2))
            else:
                print(f"Removed {training_cache.clear_cache(folder)} shared encoded cache entries.")
    elif command == "runs":
        print(json.dumps(training_runs(args.name, cache), indent=2))
    elif command == "resume":
        print(resume_dataset(args.name, args.run_id, cache, offline=args.offline, progress=_progress))
    elif command == "continue":
        print(continue_dataset(args.name, args.run_id, cache, steps=args.steps,
                               learning_rate=args.learning_rate, checkpoint_every=args.checkpoint_every,
                               gradient_accumulation=getattr(args, "gradient_accumulation", None),
                               lr_schedule=getattr(args, "lr_schedule", None),
                               warmup_steps=getattr(args, "warmup_steps", None),
                               min_lr_ratio=getattr(args, "min_lr_ratio", None),
                               preview_every=getattr(args, "preview_every", 0),
                               preview_prompt=getattr(args, "preview_prompt", None),
                               encoded_cache=getattr(args, "encoded_cache", "reuse"),
                               offline=args.offline, progress=_progress))
    elif command == "run":
        model = args.model
        if args.checkpoint:
            from .checkpoints import resolve_checkpoint
            family = resolve_checkpoint(args.checkpoint, cache, mode=args.mode).family
            if model and family != model:
                raise UpscaleError("--model does not match the selected checkpoint.")
            model = family
        options = TrainingOptions(model=model or "sd15", **{key: getattr(args, key) for key in
            ("checkpoint", "mode", "steps", "rank", "resolution", "learning_rate", "seed", "device", "precision")},
            video_frames=getattr(args, "video_frames", None),
            training_offload=getattr(args, "training_offload", "auto"),
            checkpoint_every=getattr(args, "checkpoint_every", 25),
            gradient_accumulation=getattr(args, "gradient_accumulation", 1),
            lr_schedule=getattr(args, "lr_schedule", "constant"),
            warmup_steps=getattr(args, "warmup_steps", 0),
            min_lr_ratio=getattr(args, "min_lr_ratio", 0.1))
        print(train_dataset(args.name, options, cache, offline=args.offline, progress=_progress,
                            preview_every=getattr(args, "preview_every", 0),
                            preview_prompt=getattr(args, "preview_prompt", None),
                            encoded_cache=getattr(args, "encoded_cache", "reuse")))
    return 0


def select_datasets(args, model, checkpoint):
    """Resolve ready adapters or explicitly authorise a new training run."""
    selections = []
    pending = getattr(args, "dataset", ())
    if not pending:
        return ()
    from .training import training_supported
    if not training_supported(model, args.command):
        raise UpscaleError(f"No compatible training recipe for {model} / {args.command}.")
    if args.device.startswith(("vulkan", "metal")):
        raise UpscaleError("Dataset adapters require CUDA Diffusers (or SD CPU/MPS); choose a compatible device before training.")
    if args.strict_checksums:
        raise UpscaleError("Locally trained LoRAs have no publisher checksum; disable strict checksums.")
    if args.backend == "sd.cpp":
        raise UpscaleError("Training adapters currently require Diffusers; select --backend auto or diffusers.")
    if len({name for name, _ in pending}) != len(pending):
        raise UpscaleError("Select each training dataset only once.")
    # Validate every weight before any training run, even if a later item fails.
    try:
        weights = [LoraSelection(name, float(weight)).validate().weight for name, weight in pending]
    except ValueError as exc:
        raise UpscaleError("--dataset requires NAME and a finite numeric WEIGHT.") from exc
    from .training import require_captioned
    for (name, _), weight in zip(pending, weights):
        require_captioned(dataset_dir(name, args.cache_dir))
        ref = ready_adapter(name, model, checkpoint, args.command, args.cache_dir)
        if not ref:
            opts = TrainingOptions(model=model, checkpoint=checkpoint, mode=args.command,
                                   device=args.device if args.device.startswith("cuda") else "cuda")
            desc = f"{name}: no matching trained LoRA for {checkpoint or model} ({args.command})."
            if not getattr(args, "train_missing", False):
                if not sys.stdin.isatty():
                    raise UpscaleError(desc + " Run rastermoves training run first, or explicitly use --train-missing.")
                print(desc, file=sys.stderr)
                print(f"Train now with {opts.steps} steps, rank {opts.rank}, {opts.resolution}px and LR {opts.learning_rate:g}? [y/N]", file=sys.stderr)
                if input().strip().lower() not in {"y", "yes"}:
                    raise UpscaleError("Training was declined. No inference was started.")
            ref = train_dataset(name, opts, args.cache_dir, offline=args.offline, progress=_progress)
        selections.append(LoraSelection(ref, weight))
    return tuple(selections)
