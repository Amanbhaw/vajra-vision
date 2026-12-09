"""vajra-vision core: VLM image token optimizer (pure-Python port of vajra_vlm.c).

Integer-logic faithful port. Cuts the number of image tokens a vision model is
billed for by cropping dead whitespace and resampling a screenshot to the tile
budget, while keeping text readable. Output is never larger than the input; photos
and dense pages are passed through unchanged.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, asdict

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# OpenAI vision tile-token count (exact integer formula)
# ---------------------------------------------------------------------------
def openai_tokens(w: int, h: int) -> int:
    """Tokens a high-detail image of w x h costs on OpenAI vision models."""
    if w > 2048 or h > 2048:
        if w >= h:
            h = h * 2048 // w
            w = 2048
        else:
            w = w * 2048 // h
            h = 2048
    s = min(w, h)
    if s > 768:
        w = w * 768 // s
        h = h * 768 // s
    return 85 + 170 * ((w + 511) // 512) * ((h + 511) // 512)


@dataclass
class Plan:
    nw: int
    nh: int
    median_stem_px: int
    median_band_h: int
    p15_band_h: int
    orig_tokens: int
    new_tokens: int
    bypass: bool


def _align_vastu8(keep: np.ndarray) -> None:
    """Snap kept run to an 8px grid (start and count), in place. Matches align_vastu8."""
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return
    first = int(idx[0])
    last = int(idx[-1])
    a_s = first & ~7
    keep[a_s:first] = 1
    cnt = int(keep.sum())
    rem = cnt & 7
    if rem:
        need = 8 - rem
        i = last + 1
        n = len(keep)
        while i < n and need > 0:
            if not keep[i]:
                keep[i] = 1
                need -= 1
            i += 1
        i = a_s - 1
        while i >= 0 and need > 0:
            if not keep[i]:
                keep[i] = 1
                need -= 1
            i -= 1


def _plan(rgb: np.ndarray, strict_ocr: bool) -> tuple[Plan, np.ndarray, np.ndarray]:
    """Port of collapse_sulba_v14: returns (plan, keep_r, keep_c)."""
    h, w = rgb.shape[0], rgb.shape[1]
    orig_tok = openai_tokens(w, h)
    keep_r = np.zeros(h, dtype=np.uint8)
    keep_c = np.zeros(w, dtype=np.uint8)
    if w < 32 or h < 32:
        return Plan(w, h, 4, 20, 20, orig_tok, orig_tok, True), keep_r, keep_c

    r = rgb[:, :, 0].astype(np.int32)
    g = rgb[:, :, 1].astype(np.int32)
    b = rgb[:, :, 2].astype(np.int32)
    L = ((77 * r + 150 * g + 29 * b + 128) >> 8).astype(np.int32)  # BT.601 luma

    lh = np.bincount(L.ravel(), minlength=256)
    bg = int(np.argmax(lh))

    # Sobel (interior) + Baudhayana alpha-max-beta-min magnitude, >>2, clamp 255
    gx = ((L[0:-2, 2:] + 2 * L[1:-1, 2:] + L[2:, 2:])
          - (L[0:-2, 0:-2] + 2 * L[1:-1, 0:-2] + L[2:, 0:-2]))
    gy = ((L[2:, 0:-2] + 2 * L[2:, 1:-1] + L[2:, 2:])
          - (L[0:-2, 0:-2] + 2 * L[0:-2, 1:-1] + L[0:-2, 2:]))
    ax = np.abs(gx)
    ay = np.abs(gy)
    M = np.maximum(ax, ay)
    m = np.minimum(ax, ay)
    a = M - (M >> 3) + (m >> 1)
    mag = np.maximum(M, a) >> 2
    mag = np.minimum(mag, 255).astype(np.int32)  # interior (h-2 x w-2)

    eh = np.bincount(mag.ravel(), minlength=256)
    tg = (w - 2) * (h - 2) * 85 // 100
    cum = np.cumsum(eh)
    tau = int(np.searchsorted(cum, tg, side="left"))
    if tau < 12:
        tau = 12

    is_edge = mag >= tau                       # interior
    is_card = np.abs(L[1:-1, 1:-1] - bg) >= 12  # interior
    inner = is_edge | is_card

    rf = np.zeros(h, dtype=np.int64)
    cf = np.zeros(w, dtype=np.int64)
    rf[1:-1] = inner.sum(axis=1)
    cf[1:-1] = inner.sum(axis=0)
    tot_edges = int(is_edge.sum())

    # Pingala run-length stems: horizontal runs of EDGE-only pixels, length 1..12
    median_stem = 4
    padded = np.pad(is_edge, ((0, 0), (1, 1)), constant_values=False).ravel()
    d = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    lengths = ends - starts
    lengths = lengths[(lengths >= 1) & (lengths <= 12)]
    total_stems = int(lengths.size)
    if total_stems > 0:
        sh = np.bincount(lengths, minlength=13)
        half = total_stems >> 1
        sc = 0
        for s in range(1, 13):
            sc += int(sh[s])
            if sc >= half:
                median_stem = s
                break

    # Row bands + whitespace collapse
    fr = w // 100
    band_hist = np.zeros(64, dtype=np.int64)
    total_bands = 0
    i = 0
    while i < h:
        if rf[i] > fr:
            j = i
            while j < h and rf[j] > fr:
                keep_r[j] = 1
                j += 1
            bh = j - i
            if 4 <= bh < 64:
                band_hist[bh] += 1
                total_bands += 1
            i = j
        else:
            j = i
            while j < h and rf[j] <= fr:
                j += 1
            kl = (j - i) if (j - i) <= 24 else 4
            keep_r[i:i + kl] = 1
            i = j

    median_band_h = 20
    p15_band_h = 20
    if total_bands > 0:
        hb = total_bands >> 1
        bc = 0
        for bb in range(4, 64):
            bc += int(band_hist[bb])
            if bc >= hb:
                median_band_h = bb
                break
        tgt = (total_bands * 15) // 100
        if tgt == 0 and total_bands >= 3:
            tgt = 1
        bc2 = 0
        for bb in range(4, 64):
            bc2 += int(band_hist[bb])
            if bc2 > tgt:
                p15_band_h = bb
                break

    # Column whitespace collapse
    fc = h // 100
    i = 0
    while i < w:
        if cf[i] > fc:
            keep_c[i] = 1
            i += 1
        else:
            j = i
            while j < w and cf[j] <= fc:
                j += 1
            kl = (j - i) if (j - i) <= 24 else 4
            keep_c[i:i + kl] = 1
            i = j

    _align_vastu8(keep_r)
    _align_vastu8(keep_c)

    nw = int(keep_c.sum())
    nh = int(keep_r.sum())

    rsel = keep_r.astype(bool)
    csel = keep_c.astype(bool)
    ke = is_edge & rsel[1:-1, None] & csel[None, 1:-1]
    kept_edges = int(ke.sum())
    edge_loss = kept_edges * 100 < tot_edges * 98

    tw2, th2 = nw, nh
    if median_stem >= 4 and median_band_h >= 18:
        rw = tw2 & 511
        rh = th2 & 511
        if tw2 > 512 and rw <= 160 and (tw2 - rw) * 4 >= tw2 * 3:
            tw2 -= rw
        if th2 > 512 and rh <= 160 and (th2 - rh) * 4 >= th2 * 3:
            th2 -= rh

    new_tok = openai_tokens(tw2, th2)
    bypass = (nw < 32 or nh < 32 or edge_loss or new_tok >= orig_tok
              or (strict_ocr and p15_band_h <= 11))
    if bypass:
        return (Plan(w, h, median_stem, median_band_h, p15_band_h, orig_tok, orig_tok, True),
                keep_r, keep_c)
    return (Plan(tw2, th2, median_stem, median_band_h, p15_band_h, orig_tok, new_tok, False),
            keep_r, keep_c)


def _encode(img: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


@dataclass
class Result:
    orig_w: int
    orig_h: int
    out_w: int
    out_h: int
    orig_bytes: int
    out_bytes: int
    orig_tokens: int
    out_tokens: int
    token_pct: int
    byte_pct: int
    median_stem_px: int
    median_band_h: int
    fmt: str
    bypassed: bool

    def as_dict(self) -> dict:
        return asdict(self)


def optimize_bytes(data: bytes, strict: bool = False):
    """Optimize image bytes. Returns (out_bytes, Result)."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    rgb = np.asarray(img, dtype=np.uint8)
    h, w = rgb.shape[0], rgb.shape[1]
    orig_bytes = len(data)
    plan, keep_r, keep_c = _plan(rgb, strict)

    def _pct(num, den):  # truncate toward zero, like C integer division
        if not den:
            return 0
        q = abs(num) * 100 // abs(den)
        return -q if (num < 0) else q

    def result(out_bytes, out_w, out_h, out_tok, fmt, bypassed):
        return out_bytes, Result(
            w, h, out_w, out_h, orig_bytes, len(out_bytes),
            plan.orig_tokens, out_tok,
            _pct(out_tok - plan.orig_tokens, plan.orig_tokens),
            _pct(len(out_bytes) - orig_bytes, orig_bytes),
            plan.median_stem_px, plan.median_band_h, fmt, bypassed)

    if plan.bypass:
        return result(data, w, h, plan.orig_tokens, "bypass", True)

    rsel = keep_r.astype(bool)
    csel = keep_c.astype(bool)
    crop = rgb[rsel][:, csel]
    ch, cw = crop.shape[0], crop.shape[1]
    fw, fh = plan.nw, plan.nh
    pure_crop = (fw == cw and fh == ch)

    if pure_crop:
        fin = Image.fromarray(crop, "RGB")
    else:
        fin = Image.fromarray(crop, "RGB").resize((fw, fh), Image.BOX)

    out = None
    fmt = "bypass-cap"
    out_w, out_h, out_tok = w, h, plan.orig_tokens

    if pure_crop:
        png = _encode(fin, "PNG", compress_level=6)
        if 0 < len(png) <= orig_bytes:
            out, fmt = png, "png"
        else:
            q0 = 95 if plan.median_band_h <= 16 else 90
            prev = 999
            for q in (q0, 88, 85):
                if q >= prev:
                    continue
                prev = q
                jp = _encode(fin, "JPEG", quality=q, subsampling=0)  # 4:4:4
                if 0 < len(jp) <= orig_bytes:
                    out, fmt = jp, "jpeg"
                    break
    else:
        jp = _encode(fin, "JPEG", quality=80, subsampling=2)  # 4:2:0
        if 0 < len(jp) <= orig_bytes:
            out, fmt = jp, "jpeg"

    if out is None:  # nothing fit the size cap -> keep original
        return result(data, w, h, plan.orig_tokens, "bypass-cap", True)

    return result(out, fw, fh, plan.new_tokens, fmt, False)


def optimize_image(input_path: str, output_path: str, strict: bool = False) -> Result:
    """Optimize a file on disk; writes output_path. Returns Result."""
    with open(input_path, "rb") as f:
        data = f.read()
    out, res = optimize_bytes(data, strict=strict)
    with open(output_path, "wb") as f:
        f.write(out)
    return res
