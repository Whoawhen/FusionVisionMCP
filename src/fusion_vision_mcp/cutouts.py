"""RGBA cutouts from SAM2 masks, edges refined by ViTMatte (Track N 1b, shipped 2026-12-20 on the user's decision).

VisionBench `cutout_matting_gate.py` (rules `df902d6`, result `b828c82`; AIM-500 and alphamatting.com, SAM2 masks on
the truth's box): ViTMatte's alpha had 11.8% less summed error than the raw mask (CI above 0), beat a plain blur, and
helped on hard edges too (-21.8%); pymatting gained 3.2% and failed. About half the error left is SAM2's mask away from
the edge, which matting cannot touch. `trimap`, `crop_box` and the matting step are the gate's verbatim, run at the
gate's scale (`CUTOUT_SIDE`): the image is resized to it, the mask (computed at the image's own size here, at 1024 in
the gate) resized with it, and the alpha resized back.

Raw-mask fallback (the user's 2026-12-20 decision): when ViTMatte is unavailable or fails, or the trimap has no
foreground or no background (the mask thinner than the band, or filling its crop: cases the gate did not score), the
alpha is the mask itself, and `alpha` says which.

Torch-free: scipy is imported inside the functions, the model lives in `vitmatte.py` behind `AppContext.matter`.
"""

import numpy as np
from numpy.typing import NDArray
from PIL import Image as PILImage
from PIL.Image import Image

from .constants import CUTOUT_BAND_PX, CUTOUT_SIDE
from .protocols import Matter

#: `cutout_format`: each cutout is a PNG, RGBA, cropped to its alpha's bounding box.
CUTOUT_FORMAT = "png_rgba"


def trimap(mask: NDArray[np.bool_], k: int = CUTOUT_BAND_PX) -> NDArray[np.float64]:
    """Foreground = the mask eroded by `k`, background = outside it dilated by `k`, the rest 0.5 (a (2k+1) square)."""
    from scipy import ndimage

    st = np.ones((2 * k + 1, 2 * k + 1), bool)
    fg = ndimage.binary_erosion(mask, st)
    bg = ~ndimage.binary_dilation(mask, st)
    t = np.full(mask.shape, 0.5)
    t[fg] = 1.0
    t[bg] = 0.0
    return t


def crop_box(mask: NDArray[np.bool_], k: int = CUTOUT_BAND_PX) -> tuple[int, int, int, int] | None:
    """The mask's box padded by 3k (the dilation plus a 2k margin), clipped; None for an empty mask."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    h, w = mask.shape
    p = 3 * k
    return (
        max(0, int(xs.min()) - p),
        max(0, int(ys.min()) - p),
        min(w, int(xs.max()) + p + 1),
        min(h, int(ys.max()) + p + 1),
    )


def matte_alpha(image: Image, mask: NDArray[np.bool_], matter: Matter) -> tuple[NDArray[np.float64], str | None]:
    """The gate's ViTMatte arm on `image` (RGB) and `mask` at the same size: (alpha, None), or (the mask, reason) when
    the trimap cannot be matted. Exceptions from `matter` propagate (the caller falls back)."""
    raw = mask.astype(np.float64)
    cb = crop_box(mask)
    if cb is None:
        return raw, "empty mask"
    tri = trimap(mask)
    x1, y1, x2, y2 = cb
    ct = tri[y1:y2, x1:x2]
    if not (ct == 1.0).any():
        return raw, "mask thinner than the matting band"
    if not (ct == 0.0).any():
        return raw, "mask fills its crop"
    va = np.clip(matter.alpha(image.crop((x1, y1, x2, y2)), ct), 0, 1)
    full = raw.copy()
    full[y1:y2, x1:x2] = np.where(ct == 0.5, va, ct)
    return full, None


def cutout_alpha(
    image: Image, mask: NDArray[np.bool_], matter: Matter | None
) -> tuple[NDArray[np.float64], str, str | None]:
    """(alpha at the image's own size in [0, 1], "vitmatte" or "raw_mask", fallback reason or None)."""
    raw = mask.astype(np.float64)
    if matter is None:
        return raw, "raw_mask", "ViTMatte unavailable"
    rgb = image.convert("RGB")
    w, h = rgb.size
    s = CUTOUT_SIDE / max(w, h)
    if s != 1:
        size = (max(1, round(w * s)), max(1, round(h * s)))
        small = rgb.resize(size, PILImage.Resampling.LANCZOS)
        m_small = (
            np.asarray(PILImage.fromarray(mask.astype(np.uint8) * 255).resize(size, PILImage.Resampling.BILINEAR))
            >= 128
        )
    else:
        small, m_small = rgb, mask
    try:
        a, reason = matte_alpha(small, m_small, matter)
    except Exception as e:  # noqa: BLE001 - any model failure falls back to the mask, by the user's rule
        return raw, "raw_mask", f"ViTMatte failed: {type(e).__name__}"
    if reason is not None:
        return raw, "raw_mask", reason
    if s != 1:
        a = np.asarray(
            PILImage.fromarray(a.astype(np.float32), mode="F").resize((w, h), PILImage.Resampling.BILINEAR), np.float64
        )
        a = np.clip(a, 0, 1)
    return a, "vitmatte", None


def rgba_cutout(image: Image, alpha: NDArray[np.float64]) -> tuple[Image, list[int]] | None:
    """The image's RGB with `alpha` as its alpha channel, cropped to the alpha's nonzero box: (RGBA image,
    [x1, y1, x2, y2] in the image's pixels, end-exclusive), or None when the alpha is empty."""
    a8 = np.round(alpha * 255).astype(np.uint8)
    ys, xs = np.nonzero(a8)
    if not len(ys):
        return None
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    rgba = image.convert("RGB").convert("RGBA")
    rgba.putalpha(PILImage.fromarray(a8))
    return rgba.crop((x1, y1, x2, y2)), [x1, y1, x2, y2]
