r"""Render a face crop with structural ControlNet and optional identity references.

The source and mask should be the same oriented dimensions. The control image
must be registered to that source; reference portraits have independent sizes.
This is the RasterMoves inference boundary used by a LikenessForge-style caller.
Face detection, crop selection and the final full-photograph composite remain
the caller's responsibility.

Example (first use acquires the explicitly selected model assets):

    python examples/likeness_conditioning.py face.png face-mask.png \
        --control-image face-edges.png --control-model sd15-canny \
        --reference reference-front.png --reference reference-side.png \
        --prompt "repair the face, preserve expression and lighting" \
        --cache-dir models --output outputs/repaired-face.png

Control images are treated as prepared maps unless --preprocessor canny is set.
Use --offline with an already verified local model cache.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rastermoves.conditioning import ControlNetSelection
from rastermoves.diffusion import DiffusionOptions, run_diffusion


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Face/context crop supplied by the caller.")
    parser.add_argument("mask", type=Path, help="Same-sized mask: white repaint, black preserve.")
    parser.add_argument("--control-image", type=Path, required=True)
    parser.add_argument("--control-model", help="Defaults to the selected base family's Canny model.")
    parser.add_argument("--control-scale", type=float, default=0.7)
    parser.add_argument("--preprocessor", choices=("none", "canny"), default="none")
    parser.add_argument("--reference", action="append", type=Path, default=[])
    parser.add_argument("--reference-scale", type=float, default=0.6)
    parser.add_argument("--model", choices=("sd15", "sdxl"), default="sd15")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--working-edge", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--offload", choices=("auto", "none", "model", "sequential"), default="model")
    parser.add_argument("--cache-dir", type=Path, default=Path("models"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    options = DiffusionOptions(
        mode="repaint", model=args.model, prompt=args.prompt, negative_prompt=args.negative_prompt,
        seed=args.seed, steps=24, guidance=6.0, strength=0.58,
        backend="diffusers", device=args.device, offload=args.offload, working_edge=args.working_edge,
        controlnets=(ControlNetSelection(
            model=args.control_model or f"{args.model}-canny", scale=args.control_scale,
            preprocessor=args.preprocessor,
        ),),
        reference_adapter=f"{args.model}-plus-face" if args.reference else None,
        reference_scale=args.reference_scale,
    )
    result = run_diffusion(
        options, args.output, source=args.source, mask=args.mask,
        control_images=[args.control_image], reference_images=args.reference,
        cache_dir=args.cache_dir, offline=args.offline,
        progress=lambda percent, message: print(message, flush=True),
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
