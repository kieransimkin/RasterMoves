"""CLI for the explicit registered overscan workflow."""

import json
import sys
from pathlib import Path

from .overscan import (
    DEFAULT_MAX_OUTPUT_MP,
    FAST_SUPERSAMPLE,
    OverscanGeometry,
    OverscanOptions,
    _rgb_file,
    run_overscan_layer,
)


def add_arguments(commands):
    for command in (
        "semantic-pyramid-plan",
        "semantic-pyramid-advance",
        "semantic-pyramid-review",
    ):
        q = commands.add_parser(
            command,
            help="Generic registered recursive pyramid; planning, bounded generation or exact semantic review.",
        )
        q.add_argument("--root", required=True, type=Path)
        if command != "semantic-pyramid-review":
            q.add_argument("--spec", required=True, type=Path)
        if command != "semantic-pyramid-plan":
            q.add_argument("--workspace", required=True, type=Path)
        if command == "semantic-pyramid-advance":
            q.add_argument("--turbo-root", required=True, type=Path)
            q.add_argument("--resume", action="store_true")
            q.add_argument("--max-new-tiles", type=int)
        if command == "semantic-pyramid-review":
            q.add_argument("--review", required=True, type=Path)
    fast = commands.add_parser(
        "fast-overscan-plan",
        help="Plan native fast-zoom dimensions only (no generation or model loading).",
    )
    fast.add_argument("--parent-zoom", required=True, type=float)
    fast.add_argument(
        "--parent-bounds",
        required=True,
        type=float,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
    )
    fast.add_argument("--output-size", required=True, type=int, nargs=2, metavar=("W", "H"))
    fast.add_argument("--supersample", type=int, default=FAST_SUPERSAMPLE)
    p = commands.add_parser(
        "overscan-layer",
        help="Generate one registered 2x layer, native whole-field structure then band-limited detail.",
    )
    p.add_argument(
        "input",
        type=Path,
        help="Previous accepted nominal RGB crop (never display blend).",
    )
    p.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="Dedicated checkpoint directory.",
    )
    p.add_argument("--parent-zoom", required=True, type=float)
    p.add_argument(
        "--parent-bounds",
        required=True,
        type=float,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
    )
    p.add_argument("--structure-prompt", required=True)
    p.add_argument("--detail-prompt", required=True)
    p.add_argument(
        "--turbo-root",
        required=True,
        type=Path,
        help="Exact local SD-Turbo FP16 snapshot (no downloads).",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=2047)
    p.add_argument("--detail-tile", type=int, default=800)
    p.add_argument("--detail-overlap", type=int, default=192)
    p.add_argument("--structure-edge", type=int, default=768)
    p.add_argument("--structure-backend", choices=("sd15-canny", "sd-turbo-img2img"))
    p.add_argument("--structure-strength", type=float)
    p.add_argument("--structure-steps", type=int)
    p.add_argument("--structure-prompt-weight", type=float)
    p.add_argument("--detail-prompt-weight", type=float, default=0.8)
    p.add_argument("--flow-edge", type=int, default=384)
    p.add_argument("--turbo-offload", choices=("model", "sequential", "none"), default="model")
    p.add_argument("--max-new-tiles", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate geometry only; no model or output loads.",
    )
    p.add_argument(
        "--fast-output-size",
        type=int,
        nargs=2,
        metavar=("W", "H"),
        help="Validate actual accepted parent against final fast-zoom viewport (2x default).",
    )
    p.add_argument("--supersample", type=int, default=FAST_SUPERSAMPLE)


def run_command(args):
    if args.command.startswith("semantic-pyramid-"):
        from .semantic_pyramid import (
            advance_pyramid,
            plan_pyramid,
            record_pyramid_review,
        )

        if args.command == "semantic-pyramid-plan":
            result = plan_pyramid(args.root, json.loads(args.spec.read_text(encoding="utf-8")))
        elif args.command == "semantic-pyramid-advance":
            result = advance_pyramid(
                args.root,
                args.workspace,
                json.loads(args.spec.read_text(encoding="utf-8")),
                turbo_root=args.turbo_root,
                cache_dir=args.cache_dir,
                resume=args.resume,
                max_new_tiles=args.max_new_tiles,
                progress=lambda message: print(message, file=sys.stderr),
            )
        else:
            result = record_pyramid_review(
                args.root,
                args.workspace,
                json.loads(args.review.read_text(encoding="utf-8")),
            )
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "fast-overscan-plan":
        geo = OverscanGeometry.for_fast_output(
            args.parent_zoom,
            args.parent_bounds,
            args.output_size,
            supersample=args.supersample,
        )
        layout = geo.to_dict()
        w, h = layout["output_size"]
        print(
            json.dumps(
                {
                    "status": "geometry-only",
                    "geometry": layout,
                    "output_size": args.output_size,
                    "composite_size": [v * args.supersample for v in args.output_size],
                    "supersample": args.supersample,
                    "layer_mp": w * h / 1e6,
                    "default_layer_limit_mp": DEFAULT_MAX_OUTPUT_MP,
                    "within_default_layer_limit": w * h <= DEFAULT_MAX_OUTPUT_MP * 1e6,
                },
                indent=2,
            )
        )
        return 0
    with _rgb_file(args.input) as parent:
        geo = OverscanGeometry(args.parent_zoom, tuple(args.parent_bounds), parent.size)
        if args.fast_output_size is not None:
            target = OverscanGeometry.for_fast_output(
                args.parent_zoom,
                args.parent_bounds,
                args.fast_output_size,
                supersample=args.supersample,
            )
            import math

            from ..errors import UpscaleError

            if any(a < b for a, b in zip(geo.nominal_size, target.nominal_size)) or not math.isclose(
                geo.nominal_size[0] / geo.nominal_size[1],
                target.nominal_size[0] / target.nominal_size[1],
                rel_tol=1e-8,
            ):
                raise UpscaleError(
                    "Accepted parent does not have the real native fast-zoom size/aspect; re-author the source, not an interpolation fallback."
                )
    opts = OverscanOptions(
        args.structure_prompt,
        args.detail_prompt,
        seed=args.seed,
        device=args.device,
        detail_tile=args.detail_tile,
        detail_overlap=args.detail_overlap,
        structure_edge=args.structure_edge,
        flow_edge=args.flow_edge,
        turbo_offload=args.turbo_offload,
        structure_backend=args.structure_backend,
        structure_strength=args.structure_strength,
        structure_steps=args.structure_steps,
        structure_prompt_weight=args.structure_prompt_weight,
        detail_prompt_weight=args.detail_prompt_weight,
    )
    opts.validate(geo)
    if args.dry_run:
        result = {"status": "geometry-only", "geometry": geo.to_dict()}
    else:
        result = run_overscan_layer(
            args.input,
            args.output,
            geo,
            opts,
            turbo_root=args.turbo_root,
            cache_dir=args.cache_dir,
            resume=args.resume,
            max_new_tiles=args.max_new_tiles,
            progress=lambda message: print(message, file=sys.stderr),
        )
    print(json.dumps(result, indent=2))
    return 0
