"""Generate one native registered doubling from an accepted 1536px nominal crop.

Requires exact local model assets and rastermoves[overscan]. No download.
"""
from pathlib import Path
from rastermoves.refinement import OverscanGeometry, OverscanOptions, run_overscan_layer

if __name__ == "__main__":
    result = run_overscan_layer(
        Path("parent.png"), Path("depth-01"),
        OverscanGeometry(parent_zoom=1, parent_nominal_bounds=(0, 0, 1, 1), nominal_size=(1536, 1536)),
        OverscanOptions("continuous engraved contours", "fine etched geometric ornament", device="cuda:0"),
        turbo_root=Path("models/sd-turbo"), cache_dir=Path("models"), progress=print,
    )
    if result["status"] == "accepted":
        print("Next input:", Path("depth-01") / result["nominal"]["file"])
