"""Make an original synthetic fixture and open the desktop upscaler; no downloads until requested."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from rastermoves.gui import main


def make_fixture(path: Path):
    image = Image.new("RGB", (192, 144), "#102c42")
    draw = ImageDraw.Draw(image)
    for x in range(192):
        draw.line((x, 0, x, 143), fill=(16 + x // 4, 44 + x // 3, 66 + x // 4))
    draw.ellipse((18, 18, 108, 108), fill="#f4be60", outline="#ffe3a0", width=3)
    draw.ellipse((43, 43, 83, 83), fill="#15394d")
    for x in range(118, 177, 6):
        draw.line((x, 24, x, 100), fill="#7cddcc", width=2)
    draw.rounded_rectangle((14, 116, 178, 135), radius=4, fill="#0c2233")
    draw.text((24, 119), "RASTERMOVES / 4X", fill="#fff0c8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        image.save(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path("demo-project"))
    args = parser.parse_args()
    source = make_fixture(args.project_dir / "synthetic-source.png")
    raise SystemExit(main([str(source), "--project-dir", str(args.project_dir)]))
