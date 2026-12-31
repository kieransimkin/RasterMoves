"""Disk-backed native fields: exact complementary tiles and bounded FFT projection."""

from __future__ import annotations
from pathlib import Path
import math
import numpy as np
from ..errors import UpscaleError

TILE = 864
OVERLAP = 192
ROWS = 64
COLS = 128
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def req(v, m):
    if not v:
        raise UpscaleError(m)


def _newmap(path, dtype, shape):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise UpscaleError("Existing field scratch; preserve evidence and choose new workspace")
    with path.open("xb"):
        pass
    return np.memmap(path, mode="w+", dtype=dtype, shape=shape)


def axis_positions(length, tile=TILE, overlap=OVERLAP):
    req(
        type(length) is int
        and type(tile) is int
        and type(overlap) is int
        and length >= tile
        and 0 < overlap < tile // 2,
        "valid exact tile geometry",
    )
    n = math.ceil((length - tile) / (tile - overlap)) + 1
    p = [round(i * (length - tile) / (n - 1)) for i in range(n)] if n > 1 else [0]
    req(
        p[0] == 0
        and p[-1] + tile == length
        and all(tile // 2 <= p[i] - p[i - 1] < tile for i in range(1, len(p))),
        "no triple or uncovered overlap",
    )
    return p


def axis_weight(p, i, tile=TILE):
    w = np.ones(tile, np.float32)

    def ramp(n):
        x = (np.arange(n, dtype=np.float64) + 0.5) / n
        return np.asarray(x * x * (3 - 2 * x), np.float32)

    if i:
        n = p[i - 1] + tile - p[i]
        w[:n] = ramp(n)
    if i + 1 < len(p):
        n = p[i] + tile - p[i + 1]
        w[-n:] = 1 - ramp(n)
    return w


def prove_axis(length, p, tile=TILE):
    w = np.zeros(length, np.float32)
    for i, x in enumerate(p):
        w[x : x + tile] += axis_weight(p, i, tile)
    req(np.max(np.abs(w - 1)) <= 2e-7, "complementary overlap")
    return float(np.max(np.abs(w - 1)))


def tile_plan(w, h, tile=TILE, overlap=OVERLAP):
    xs = axis_positions(w, tile, overlap)
    ys = axis_positions(h, tile, overlap)
    return xs, ys, float(max(prove_axis(w, xs, tile), prove_axis(h, ys, tile)))


def overlap_assemble(w, h, load_tile, path, tile=TILE, overlap=OVERLAP):
    xs, ys, err = tile_plan(w, h, tile, overlap)
    a = _newmap(path, np.float32, (h, w, 3))
    a[:] = 0
    for iy, y in enumerate(ys):
        wy = axis_weight(ys, iy, tile)
        for ix, x in enumerate(xs):
            tile_rgb = load_tile(iy * len(xs) + ix, x, y)
            req(tile_rgb.shape == (tile, tile, 3) and tile_rgb.dtype == np.uint8, "actual RGB tile geometry")
            ww = wy[:, None] * axis_weight(xs, ix, tile)[None, :]
            a[y : y + tile, x : x + tile] += tile_rgb.astype(np.float32) * ww[..., None]
    a.flush()
    return a, err


def quantize(a, path):
    h, w, _ = a.shape
    out = _newmap(path, np.uint8, a.shape)
    for y in range(0, h, ROWS):
        out[y : y + ROWS] = np.rint(np.clip(a[y : y + ROWS], 0, 255)).astype(np.uint8)
    out.flush()
    return out


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def fft_project_channel(base, generated, k, path, out_path, pad=64, cx=0.25, cy=0.25):
    h, w, _ = base.shape
    pad = min(pad, h - 1, w - 1)
    hp, wp = h + 2 * pad, w + 2 * pad
    iy = np.pad(np.arange(h), pad, mode="reflect")
    ix = np.pad(np.arange(w), pad, mode="reflect")
    fw = wp // 2 + 1
    fy = np.abs(np.fft.fftfreq(hp))[:, None] / cy
    fx = np.fft.rfftfreq(wp)[None, :] / cx
    dt = np.fft.rfft(np.zeros((1, wp), np.float32)).dtype
    tmp = _newmap(path, np.complex128, (hp, fw))
    for y in range(0, hp, ROWS):
        yi = iy[y : y + ROWS]
        a = generated[yi[:, None], ix[None, :], k].astype(np.float32) - base[
            yi[:, None], ix[None, :], k
        ].astype(np.float32)
        tmp[y : y + len(yi)] = np.fft.rfft(a, axis=1)
    for x in range(0, fw, COLS):
        q = np.maximum(fy, fx[:, x : x + COLS])
        t = smoothstep((q - 1) / 0.1) * smoothstep((1.6 - q) / 0.22)
        v = np.fft.fft(np.asarray(tmp[:, x : x + COLS], dtype=dt), axis=0) * t
        tmp[:, x : x + COLS] = np.fft.ifft(v, axis=0)
    tmp.flush()
    out = _newmap(out_path, np.float64, (h, w))
    for y in range(0, h, ROWS):
        out[y : y + ROWS] = np.fft.irfft(np.asarray(tmp[y + pad : y + pad + min(ROWS, h - y)]), n=wp, axis=1)[
            :, pad : pad + w
        ]
    out.flush()
    del tmp
    return out


def apply_detail(base, generated, scratch, out_path, gain=1.35):
    req(
        base.shape == generated.shape
        and base.dtype == generated.dtype == np.uint8
        and base.ndim == 3
        and base.shape[-1] == 3,
        "actual matching full RGB fields",
    )
    req(math.isfinite(gain) and 0 < gain <= 4, "explicit detail gain bound")
    scratch = Path(scratch)
    scratch.mkdir(exist_ok=False)
    out = _newmap(out_path, np.uint8, base.shape)
    clipped = 0
    for k in range(3):
        f = fft_project_channel(base, generated, k, scratch / f"fft-{k}.dat", scratch / f"project-{k}.dat")
        for y in range(0, base.shape[0], ROWS):
            mix = base[y : y + ROWS, :, k] + gain * f[y : y + ROWS]
            clipped += int(np.count_nonzero((mix < 0) | (mix > 255)))
            out[y : y + ROWS, :, k] = np.rint(np.clip(mix, 0, 255)).astype(np.uint8)
        del f
        (scratch / f"fft-{k}.dat").unlink()
        (scratch / f"project-{k}.dat").unlink()
    out.flush()
    return out, clipped / base.size


def spectral_metrics(base, result, scratch):
    req(
        base.shape == result.shape
        and base.dtype == result.dtype == np.uint8
        and base.ndim == 3
        and base.shape[-1] == 3
        and min(base.shape[:2]) >= 4,
        "actual matched RGB fields",
    )
    h, w, _ = base.shape
    fw = w // 2 + 1
    tmp = _newmap(scratch, np.complex128, (h, fw))
    wx = np.hanning(w)
    wy = np.hanning(h)
    sum2 = 0.0
    rs = np.zeros((4, 4), np.float64)
    rn = np.zeros((4, 4), np.int64)
    ys = np.array_split(np.arange(h), 4)
    xs = np.array_split(np.arange(w), 4)
    for y in range(0, h, ROWS):
        delta = result[y : y + ROWS].astype(np.float32) @ LUMA - base[y : y + ROWS].astype(np.float32) @ LUMA
        sum2 += float(np.sum(delta.astype(np.float64) ** 2))
        tmp[y : y + len(delta)] = np.fft.rfft(delta * wy[y : y + len(delta), None] * wx[None, :], axis=1)
        for iy, yi in enumerate(ys):
            lo = max(y, int(yi[0]))
            hi = min(y + len(delta), int(yi[-1]) + 1)
            if hi <= lo:
                continue
            for ix, xi in enumerate(xs):
                a = delta[lo - y : hi - y, xi[0] : xi[-1] + 1].astype(np.float64)
                rs[iy, ix] += np.sum(a * a)
                rn[iy, ix] += a.size
    fy = np.abs(np.fft.fftfreq(h))[:, None] / 0.25
    fx = np.fft.rfftfreq(w)[None, :] / 0.25
    total = inside = 0.0
    for x in range(0, fw, COLS):
        v = abs(np.fft.fft(np.asarray(tmp[:, x : x + COLS]), axis=0)) ** 2
        q = np.maximum(fy, fx[:, x : x + COLS])
        total += float(v.sum())
        inside += float(v[(q >= 1) & (q <= 1.6)].sum())
    del tmp
    Path(scratch).unlink()
    return dict(
        band_energy_fraction=inside / total if total > 0 else 0.0,
        luma_rms=math.sqrt(sum2 / (h * w)),
        region_rms=np.sqrt(rs / rn).reshape(-1).tolist(),
        cutoff_frequency_xy=[0.25, 0.25],
        band_upper_xy=[0.4, 0.4],
    )
