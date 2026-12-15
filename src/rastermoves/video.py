"""Stream timestamped video frames through one RasterMoves model session."""
from fractions import Fraction
import os
from pathlib import Path
from rastermoves.temporary import TemporaryDirectory

from .errors import UpscaleError
from .pipeline import target_size

VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}


def _av():
    try:
        import av
    except ImportError as exc:
        raise UpscaleError("Install video support with pip install 'rastermoves[video]'.") from exc
    return av


def _video_stream(container):
    for stream in container.streams.video:
        if not (stream.disposition & type(stream.disposition).attached_pic):
            return stream
    raise UpscaleError("Input contains no video track.")


def poster(source):
    with _av().open(str(source)) as container:
        frame = next(container.decode(_video_stream(container)), None)
        if frame is None:
            raise UpscaleError("Video has no decodable frames.")
        return frame.to_image()


def upscale_video(source, output, upscaler, *, overwrite=False, on_frame=None, **image_options):
    """Encode H.264 and remux all audio. Publish only after encoder and muxer close."""
    av = _av()
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve() or (output.exists() and source.samefile(output)):
        raise UpscaleError("Choose different input and output files.")
    if output.suffix.lower() not in {".mkv", ".mp4"}:
        raise UpscaleError("Choose an .mp4 or .mkv output.")
    if output.exists() and not overwrite:
        raise UpscaleError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".rastermoves-") as scratch:
        stage = Path(scratch) / ("video" + output.suffix.lower())
        with av.open(str(source)) as reader, av.open(str(stage), "w") as writer:
            video = _video_stream(reader)
            encoded = writer.add_stream("libx264", rate=video.average_rate or 30)
            encoded.codec_context.time_base = video.time_base
            encoded.options = {"crf": "18", "tune": "zerolatency"}
            encoded.width, encoded.height = target_size(
                video.width, video.height, upscaler.load().scale, scale=image_options.get("scale"),
                target_width=image_options.get("width"), target_height=image_options.get("height"),
                long_edge=image_options.get("long_edge"))
            encoded.pix_fmt = "yuv420p" if encoded.width % 2 == encoded.height % 2 == 0 else "yuv444p"
            encoded.codec_context.sample_aspect_ratio = video.sample_aspect_ratio or Fraction(1)
            audio = {s.index: writer.add_stream_from_template(s) for s in reader.streams.audio}
            count = 0
            previous = None
            for packet in reader.demux(video, *reader.streams.audio):
                if packet.stream.index in audio:
                    if packet.dts is not None:
                        packet.stream = audio[packet.stream.index]
                        writer.mux(packet)
                    continue
                for frame in packet.decode():
                    if frame.pts is None or (previous is not None and frame.pts <= previous):
                        raise UpscaleError("Video requires increasing presentation timestamps.")
                    previous = frame.pts
                    if frame.rotation or frame.interlaced_frame:
                        raise UpscaleError("Normalize rotation and deinterlace before upscaling.")
                    if on_frame:
                        on_frame(count + 1, video.frames)
                    image = upscaler.upscale_image(frame.to_image(), record_report=False, **image_options)
                    if image.size != (encoded.width, encoded.height):
                        raise UpscaleError("Video dimensions changed during processing.")
                    picture = av.VideoFrame.from_image(image.convert("RGB"))
                    picture.pts, picture.time_base = frame.pts, frame.time_base
                    for result in encoded.encode(picture):
                        if frame.duration:
                            result.duration = frame.duration
                        writer.mux(result)
                    count += 1
            if not count:
                raise UpscaleError("Video has no decodable frames.")
            for result in encoded.encode():
                writer.mux(result)
        if overwrite:
            os.replace(stage, output)
        else:
            os.link(stage, output)
    return output
