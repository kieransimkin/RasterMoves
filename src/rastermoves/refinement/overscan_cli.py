"""CLI for the explicit registered overscan workflow."""
import json
from pathlib import Path
import sys

from .overscan import OverscanGeometry, OverscanOptions, run_overscan_layer, _rgb_file


def add_arguments(commands):
    p=commands.add_parser("overscan-layer",help="Generate one registered 2x layer, native whole-field structure then band-limited detail.")
    p.add_argument("input",type=Path,help="Previous accepted nominal RGB crop (never display blend).")
    p.add_argument("-o","--output",required=True,type=Path,help="Dedicated checkpoint directory.")
    p.add_argument("--parent-zoom",required=True,type=float)
    p.add_argument("--parent-bounds",required=True,type=float,nargs=4,metavar=("X","Y","W","H"))
    p.add_argument("--structure-prompt",required=True)
    p.add_argument("--detail-prompt",required=True)
    p.add_argument("--turbo-root",required=True,type=Path,help="Exact local SD-Turbo FP16 snapshot (no downloads).")
    p.add_argument("--device",default="cuda")
    p.add_argument("--seed",type=int,default=2047)
    p.add_argument("--detail-tile",type=int,default=800)
    p.add_argument("--detail-overlap",type=int,default=192)
    p.add_argument("--structure-edge",type=int,default=768)
    p.add_argument("--flow-edge",type=int,default=384)
    p.add_argument("--turbo-offload",choices=("model","sequential","none"),default="model")
    p.add_argument("--max-new-tiles",type=int)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--dry-run",action="store_true",help="Validate geometry only; no model or output loads.")


def run_command(args):
    with _rgb_file(args.input) as parent:
        geo=OverscanGeometry(args.parent_zoom,tuple(args.parent_bounds),parent.size)
    opts=OverscanOptions(args.structure_prompt,args.detail_prompt,seed=args.seed,device=args.device,
                         detail_tile=args.detail_tile,detail_overlap=args.detail_overlap,
                         structure_edge=args.structure_edge,flow_edge=args.flow_edge,turbo_offload=args.turbo_offload)
    opts.validate(geo)
    if args.dry_run:
        result={"status":"geometry-only","geometry":geo.to_dict()}
    else:
        result=run_overscan_layer(args.input,args.output,geo,opts,turbo_root=args.turbo_root,cache_dir=args.cache_dir,
                                  resume=args.resume,max_new_tiles=args.max_new_tiles,
                                  progress=lambda message:print(message,file=sys.stderr))
    print(json.dumps(result,indent=2))
    return 0
