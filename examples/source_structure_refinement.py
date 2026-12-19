"""Refine an image against its source edges using already provisioned models.

Run from an environment with this source installed as ``.[controlnet]``.
No models are downloaded. Output publication uses RasterMoves' existing writer.
"""
from __future__ import annotations

import argparse

from rastermoves.conditioning import ControlNetSelection
from rastermoves.refinement.api import Refiner
from rastermoves.refinement.specs import RefineOptions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--prompt", default="faithful shapes and finely restored detail")
    parser.add_argument("--family", choices=("sd15", "sdxl"), default="sd15")
    parser.add_argument("--tile-guide", action="store_true", help="Load a second, Tile ControlNet")
    parser.add_argument("--edge-scale", type=float, default=0.75)
    parser.add_argument("--tile-scale", type=float, default=0.5)
    parser.add_argument("--end", type=float, default=0.85)
    parser.add_argument("--strength", type=float, default=0.35)
    parser.add_argument("--seed", type=float, default=1842.5)
    parser.add_argument("--models", default="models")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--offload", choices=("none", "model", "sequential"), default=None)
    args = parser.parse_args()
    guides = []
    if args.tile_guide:
        guides.append(ControlNetSelection(f"{args.family}-tile", scale=args.tile_scale))
    guides.append(ControlNetSelection(f"{args.family}-canny", scale=args.edge_scale,
                                      end=args.end, preprocessor="canny"))
    options = RefineOptions(
        prompt=args.prompt, strength=args.strength, seed=args.seed,
        tile=512 if args.family == "sd15" else 1024,
        color_match=True, controlnets=tuple(guides),
    )
    offload = args.offload or ("model" if args.device == "cuda" else "none")
    with Refiner(f"{args.family}-tile", options=options, offline=True,
                 cache_dir=args.models, device=args.device, offload=offload) as refiner:
        print(refiner.refine_file(args.source, args.output))


if __name__ == "__main__":
    main()
