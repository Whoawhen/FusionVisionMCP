"""Saves annotated images, cutouts and depth maps to a temp folder, and deletes the old ones."""

import os
import stat
import tempfile
import time
import uuid
from collections.abc import Sequence

from PIL import Image, ImageDraw, ImageFont

#: Annotated images older than this are deleted when a new one is saved (Output_And_Ingestion_Plan step 16), so the
#: folder does not grow without end. A returned path stays valid at least this long.
ANNOTATED_KEEP_SECONDS = 24 * 60 * 60

#: Box colours: the first box of `detect_objects` (the one to trust) and the candidates after it. Counted boxes, all
#: of which count, use `TOP_COLOUR`. Black label text reads on both.
TOP_COLOUR = "#00e5ff"
CANDIDATE_COLOUR = "#ffb000"


def _temp_dir() -> str:
    """Where the files go. On Linux and macOS the name holds the user id, since users can share `/tmp`."""
    getuid = getattr(os, "getuid", None)  # Windows has none, and its temp folder is already per user
    name = ".fusion_vision_temp" if getuid is None else f".fusion_vision_temp_{getuid()}"
    return os.path.join(tempfile.gettempdir(), name)


def _ready_temp_dir() -> str:
    """`_temp_dir()`, created if needed (private to this user) and with its old files pruned.

    The name is predictable, so on a shared `/tmp` someone else could have made it first: a folder that is a link or
    belongs to another user is refused with an `OSError`.
    """
    temp_dir = _temp_dir()
    os.makedirs(temp_dir, mode=0o700, exist_ok=True)
    getuid = getattr(os, "getuid", None)
    if getuid is not None:
        found = os.lstat(temp_dir)
        if not stat.S_ISDIR(found.st_mode) or found.st_uid != getuid():
            raise OSError(f"The temp folder {temp_dir} belongs to another user or is a link. Remove it and try again.")
    prune_annotated(temp_dir)
    return temp_dir


#: The files this module writes and prunes: annotated images, cutouts and depth maps.
_PRUNED: tuple[tuple[str, str], ...] = (("annotated_", ".jpg"), ("cutout_", ".png"), ("depth_", ".png"))


def prune_annotated(temp_dir: str, now: float | None = None, keep_seconds: float = ANNOTATED_KEEP_SECONDS) -> int:
    """Delete `annotated_*.jpg`, `cutout_*.png`, and `depth_*.png` files older than `keep_seconds` from `temp_dir`;
    returns how many went."""
    now = time.time() if now is None else now
    removed = 0
    try:
        names = os.listdir(temp_dir)
    except OSError:
        return 0
    for name in names:
        if not any(name.startswith(pre) and name.endswith(suf) for pre, suf in _PRUNED):
            continue
        path = os.path.join(temp_dir, name)
        try:
            if now - os.path.getmtime(path) > keep_seconds:
                os.remove(path)
                removed += 1
        except OSError:
            continue  # in use or already gone; the next save tries again
    return removed


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont | None:
    try:
        return ImageFont.load_default(size=size)
    except (OSError, TypeError):  # TypeError: a Pillow too old for a sized default font
        try:
            return ImageFont.load_default()
        except OSError:
            return None


def save_annotated_image(
    image: Image.Image,
    boxes: list[list[float]],
    labels: list[str] | None = None,
    scores: Sequence[float | None] | None = None,
    top_first: bool = False,
) -> str:
    """
    Draws bounding boxes and labels on a copy of the image, saves it to a local temp directory, and returns the
    absolute file path.

    Line width and font scale with the image (`max(width, height)`), each label reads `#i label (score)`, and with
    `top_first` the first box is drawn in `TOP_COLOUR` and the rest in `CANDIDATE_COLOUR` (`detect_objects`' "top" and
    "candidate"). A label goes above its box, or inside it when the box touches the top edge. Files older than
    `ANNOTATED_KEEP_SECONDS` are pruned first.
    """
    temp_dir = _ready_temp_dir()

    # Convert rather than copy: the output is saved as JPEG, which cannot encode an
    # alpha channel, so an RGBA source (any transparent PNG -- `get_images` does not
    # normalise mode) raised `OSError: cannot write mode RGBA as JPEG`. Converting also
    # makes the box and label render correctly on a grayscale or palette source.
    img_draw = image.convert("RGB")
    draw = ImageDraw.Draw(img_draw)
    longest = max(img_draw.size)
    width = max(2, round(longest / 300))
    font = _font(max(12, round(longest / 60)))

    for i, box in enumerate(boxes):
        colour = CANDIDATE_COLOUR if top_first and i > 0 else TOP_COLOUR
        x1, y1, x2, y2 = (float(v) for v in box)
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=width)
        if font is None:
            continue
        text = f"#{i}"
        if labels and i < len(labels) and labels[i]:
            text += f" {labels[i]}"
        if scores is not None and i < len(scores) and scores[i] is not None:
            text += f" ({float(scores[i]):.2f})"  # type: ignore[arg-type]
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        height = bottom - top + 2 * width
        # Above the box when there is room; inside its top edge when the box touches the top of the image.
        label_y = y1 - height if y1 - height >= 0 else y1
        label_x = min(max(0.0, x1), max(0.0, img_draw.width - (right - left) - 2 * width))
        draw.rectangle([label_x, label_y, label_x + right - left + 2 * width, label_y + height], fill=colour)
        draw.text((label_x + width - left, label_y + width - top), text, fill="black", font=font)

    filename = f"annotated_{uuid.uuid4().hex[:8]}.jpg"
    filepath = os.path.abspath(os.path.join(temp_dir, filename))
    img_draw.save(filepath, "JPEG")
    return filepath


def save_cutout(rgba: Image.Image) -> str:
    """Save an RGBA cutout as PNG in the same temp directory (pruned on the same 24-hour rule); returns its path."""
    temp_dir = _ready_temp_dir()
    filepath = os.path.abspath(os.path.join(temp_dir, f"cutout_{uuid.uuid4().hex[:8]}.png"))
    rgba.save(filepath, "PNG")
    return filepath


def save_depth_map(gray: Image.Image) -> str:
    """Save `estimate_depth`'s greyscale depth map (white = nearest) as PNG in the same temp directory, pruned on the
    same 24-hour rule; returns its path."""
    temp_dir = _ready_temp_dir()
    filepath = os.path.abspath(os.path.join(temp_dir, f"depth_{uuid.uuid4().hex[:8]}.png"))
    gray.save(filepath, "PNG")
    return filepath
