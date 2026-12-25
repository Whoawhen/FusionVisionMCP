"""Looks for signs of AI generators in an image's metadata."""

import json
import logging
import re
from collections.abc import Mapping
from typing import Any

from PIL import Image
from PIL.ExifTags import TAGS

logger = logging.getLogger(__name__)

# Known tags that heavily imply synthetic generation
# e.g., Midjourney, DALL-E, Stable Diffusion usually leave Software tags
SUSPICIOUS_SOFTWARE_KEYWORDS = ["midjourney", "dall-e", "stable diffusion", "comfyui", "ai generated"]

#: Generator names added 2026-12-07 (Output_And_Ingestion_Plan step 14), matched as whole words so a photo tool whose
#: name merely contains one ("Imagenomic") is not flagged. `SUSPICIOUS_SOFTWARE_KEYWORDS` keeps its substring match.
GENERATOR_SOFTWARE_WORDS: tuple[str, ...] = (
    "flux",
    "firefly",
    "imagen",
    "ideogram",
    "recraft",
    "grok",
    "gpt-image",
    "dall·e",
    "novelai",
    "invokeai",
    "leonardo.ai",
)
_GENERATOR_SOFTWARE_RE = re.compile(
    r"(?<![\w-])(?:" + "|".join(re.escape(w) for w in GENERATOR_SOFTWARE_WORDS) + r")(?!\w)", re.IGNORECASE
)

#: IPTC digital source types for generated media, as XMP writes them (Adobe, OpenAI, Google and others embed these):
#: `trainedAlgorithmicMedia` and `compositeWithTrainedAlgorithmicMedia`.
_XMP_GENERATED_RE = re.compile(r"(?:composite[Ww]ith)?[Tt]rainedAlgorithmicMedia")


def extract_metadata(image: Image.Image) -> dict[str, Any]:
    """Extract EXIF and basic info from a PIL Image."""
    meta = {}

    # Basic info
    if "Software" in image.info:
        meta["Software"] = image.info["Software"]

    # EXIF data
    try:
        exif_data = image.getexif()
        if exif_data:
            for tag_id, value in exif_data.items():
                tag_name = TAGS.get(tag_id, tag_id)
                # Filter out raw byte blobs that might clutter or crash JSON
                if isinstance(value, bytes):
                    continue
                # TAGS.get returns the raw integer id for a tag it does not know.
                meta[str(tag_name)] = value
    except Exception as e:  # noqa: BLE001 - EXIF parsing; a malformed tag must never fail the tool
        logger.debug(f"Failed to parse EXIF: {e}")

    return meta


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value if isinstance(value, str) else ""


def _short(text: str, limit: int = 80) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= limit else one_line[: limit - 1] + "…"


def _comfy_graph(text: str) -> bool:
    """A ComfyUI `prompt` (node id -> {class_type, inputs}) or `workflow` ({nodes, links}) JSON chunk."""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return False
    if not isinstance(data, dict):
        return False
    if isinstance(data.get("nodes"), list) and "links" in data:
        return True
    return any(isinstance(node, dict) and "class_type" in node for node in data.values())


def _generator_chunks(info: Mapping[Any, Any]) -> list[tuple[str, str]]:
    """(where, what) for each explicit generator record in `image.info`. Each check needs a structure a generator
    writes, never a missing field: Automatic1111/Forge's `parameters` text (`Steps:` with `Sampler:` or `CFG scale:`),
    ComfyUI's `prompt` / `workflow` graphs, InvokeAI's metadata chunks, NovelAI's `Software`, and an XMP digital source
    type of trained algorithmic media."""
    found: list[tuple[str, str]] = []
    params = _text(info.get("parameters"))
    if "Steps:" in params and ("Sampler:" in params or "CFG scale:" in params):
        found.append(("PNG 'parameters' chunk", f"Automatic1111/Forge generation parameters: '{_short(params)}'"))
    for key in ("prompt", "workflow"):
        if _comfy_graph(_text(info.get(key))):
            found.append((f"PNG '{key}' chunk", "a ComfyUI node graph"))
    for key in ("invokeai_metadata", "invokeai_graph", "sd-metadata"):
        if _text(info.get(key)).strip():
            found.append((f"PNG '{key}' chunk", "InvokeAI generation metadata"))
    for key in ("xmp", "XML:com.adobe.xmp"):
        match = _XMP_GENERATED_RE.search(_text(info.get(key)))
        if match:
            found.append(("XMP", f"IPTC digital source type '{match.group(0)}' (generated media)"))
            break
    return found


def analyze_metadata_anomalies(image: Image.Image) -> list[dict[str, str]]:
    """Checks for metadata signatures that indicate the image is AI generated.

    Returns a list of anomaly dicts (evidence).

    A hit here is strong evidence; an empty result is **no evidence either way**, and must
    not be reported as "not AI generated". It reads the `Software` tag against a fixed list of
    generator names and, since 2026-12-07, the records generators themselves write into the
    file (Automatic1111/Forge and ComfyUI PNG chunks, InvokeAI metadata, an XMP digital source
    type of trained algorithmic media). It only catches a generator that labelled its own output
    and whose label survived: re-saving, screenshotting, stripping metadata, or any upload
    pipeline that normalises it all defeat it, as does any generator not covered. Recall is
    therefore low and precision near total -- deliberately, since the alternative (inferring
    synthesis from *missing* EXIF) produces false positives on every edited or exported
    photograph. Every check needs something present; nothing is inferred from an absence.
    """
    anomalies: list[dict[str, str]] = []
    meta = extract_metadata(image)

    software = meta.get("Software", "")
    if isinstance(software, str) and software:
        lower_software = software.lower()
        hit = next((kw for kw in SUSPICIOUS_SOFTWARE_KEYWORDS if kw in lower_software), None)
        if hit is None and _GENERATOR_SOFTWARE_RE.search(software):
            hit = "generator name"
        if hit is not None:
            anomalies.append(
                {
                    "claim": "Image metadata indicates synthetic origin",
                    "evidence": f"Found '{software}' in EXIF Software tag.",
                    "source": "EXIF Forensics",
                }
            )

    for where, what in _generator_chunks(image.info):
        anomalies.append(
            {
                "claim": "Image metadata indicates synthetic origin",
                "evidence": f"Found {what} in the {where}.",
                "source": "Metadata Forensics",
            }
        )

    # Further heuristics could check for impossibly missing EXIF (e.g. claims to be photo but no ISO/FocalLength)
    # but we will stick to explicit positive flags to minimize false positives.
    return anomalies
