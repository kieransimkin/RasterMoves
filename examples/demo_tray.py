"""Publish synthetic tiles and completed images to a running RasterMoves Tray."""
import argparse
import time

from PIL import Image, ImageDraw

from rastermoves.moves import MovesService


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=1.2)
    args = parser.parse_args()
    if not 0 <= args.interval <= 30:
        parser.error("--interval must be 0–30 seconds")
    service = MovesService().start()
    try:
        print(f"Waiting for RasterMoves Tray to subscribe to PID {service.pid}…", flush=True)
        if not service.interested.wait(30):
            parser.exit(1, "No subscriber. Start rastermoves-tray from the same account.\n")
        canvas = Image.new("RGB", (640, 480), "#152538")
        draw = ImageDraw.Draw(canvas)
        for index, (x, y, color) in enumerate([(0, 0, "#52a8c7"), (320, 0, "#e6a158"),
                                                (0, 240, "#7c9b72"), (320, 240, "#b397d6")], 1):
            draw.rectangle((x, y, x + 319, y + 239), fill=color)
            draw.ellipse((x + 60, y + 40, x + 260, y + 200), fill="#152538")
            service.publish(canvas.crop((x, y, x + 320, y + 240)), "tile", phase="synthetic demo",
                            canvas=[640, 480], rect=[x, y, 320, 240], tile_index=index, tile_count=4)
            time.sleep(args.interval)
        service.publish(canvas, "stitched", phase="synthetic demo")
        time.sleep(args.interval)
        service.publish(canvas, "final", phase="synthetic demo")
        print("Published four tiles, a stitched canvas, and a final image.")
    finally:
        service.close()


if __name__ == "__main__":
    main()
