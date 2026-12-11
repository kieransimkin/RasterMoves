from fractions import Fraction

import pytest
from PIL import Image

from rastermoves.errors import UpscaleError
from rastermoves.video import poster, upscale_video

av = pytest.importorskip("av")


class DoubleSize:
    scale = 2

    def load(self):
        return self

    def upscale_image(self, image, **options):
        return image.resize((image.width * 2, image.height * 2))


def make_clip(path):
    with av.open(str(path), "w") as out:
        video = out.add_stream("libx264", rate=60)
        video.width, video.height = 32, 24
        video.codec_context.time_base = Fraction(1, 600)
        video.options = {"tune": "zerolatency"}
        audio = out.add_stream("aac", rate=48000)
        tone = av.AudioFrame(format="fltp", layout="stereo", samples=4096)
        tone.sample_rate = 48000
        tone.pts = 0
        for plane in tone.planes:
            plane.update(bytes(plane.buffer_size))
        out.mux(audio.encode(tone))
        out.mux(audio.encode(None))
        for index, pts in enumerate([0, 10, 30, 40]):
            frame = av.VideoFrame.from_image(Image.new("RGB", (32, 24), (index * 70, 0, 0)))
            frame.pts, frame.time_base = pts, Fraction(1, 600)
            out.mux(video.encode(frame))
        out.mux(video.encode(None))


def frames(path):
    with av.open(str(path)) as container:
        return [(f.pts * f.time_base, f.width, f.height) for f in container.decode(video=0)]


def audio_packets(path):
    with av.open(str(path)) as container:
        return [(p.pts * p.time_base, bytes(p)) for p in container.demux(audio=0) if p.size]


def test_video_timing_audio_and_collision(tmp_path):
    source, output = tmp_path / "source.mp4", tmp_path / "output.mp4"
    make_clip(source)
    upscale_video(source, output, DoubleSize())
    assert frames(output) == [(pts, w * 2, h * 2) for pts, w, h in frames(source)]
    assert audio_packets(source) == audio_packets(output)
    assert poster(output).size == (64, 48)
    with pytest.raises(UpscaleError, match="already exists"):
        upscale_video(source, output, DoubleSize())
    with pytest.raises(UpscaleError, match="different"):
        upscale_video(source, source, DoubleSize(), overwrite=True)


def test_interruption_preserves_destination(tmp_path):
    source, output = tmp_path / "source.mp4", tmp_path / "output.mkv"
    make_clip(source)
    output.write_bytes(b"previous")

    def cancel(index, total):
        if index == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        upscale_video(source, output, DoubleSize(), overwrite=True, on_frame=cancel)
    assert output.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {output, source}
