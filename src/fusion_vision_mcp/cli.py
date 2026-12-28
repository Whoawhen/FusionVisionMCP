"""The `fusion-vision-mcp` command: its options, and starting the server."""

import io
import logging
import sys
import threading
from typing import Final, Literal

import rich_click as click

from . import (
    CAPTION_MODELS,
    DEFAULT_AESTHETIC_MODEL,
    DEFAULT_FLORENCE2_MODEL,
    DEFAULT_GROUNDING_DINO_MODEL,
    DEFAULT_MOONDREAM_MODEL,
    DEFAULT_MOONDREAM_REVISION,
    DEFAULT_SAM2_MODEL,
    SERVER_NAME,
    VQA_MODELS,
    access,
    server,
)
from .access import ALLOW_LOCAL_NETWORK_ENV, ALLOW_URLS_ENV
from .constants import MEMORY_RESERVE_GB

#: Named presets for `--memory-mode`, in minutes of inactivity before a model is
#: released. "persistent" is 0 because a timeout of 0 never schedules a release,
#: which is exactly what it means.
MEMORY_MODE_MINUTES: Final[dict[str, float]] = {
    "aggressive": 5.0,
    "standard": 10.0,
    "persistent": 0.0,
}

DEFAULT_MEMORY_MODE: Final[str] = "standard"

#: Hosts the streamable-http server treats as local. The first is the default. The MCP SDK turns on
#: DNS-rebinding protection (Host and Origin checks) by itself only for these.
LOOPBACK_HOSTS: Final[tuple[str, ...]] = ("127.0.0.1", "localhost", "::1")

#: An uncommon port, so the shared server doesn't collide with the 8000/8080 every dev server picks.
DEFAULT_HTTP_PORT: Final[int] = 8765


def _check_minutes(minutes: float, option: str) -> None:
    """Refuse an idle time the release timer cannot wait for: it would die, and models would never be released."""
    if minutes < 0:
        raise click.BadParameter("minutes cannot be negative.", param_hint=option)
    if not minutes * 60 <= threading.TIMEOUT_MAX:  # also refuses nan
        raise click.BadParameter("too many minutes; use persistent (or 0) to never release models.", param_hint=option)


def resolve_memory_mode(memory_mode: str) -> float:
    """Turns a `--memory-mode` value into minutes of idle time before models are released.

    Accepts a preset name or a bare number of minutes, so the single option covers
    both the presets and the user-defined case. 0 means never release.
    """
    mode = memory_mode.strip().lower()
    if mode in MEMORY_MODE_MINUTES:
        return MEMORY_MODE_MINUTES[mode]

    try:
        minutes = float(mode)
    except ValueError:
        raise click.BadParameter(
            f"{memory_mode!r} is not a preset ({', '.join(MEMORY_MODE_MINUTES)}) or a number of minutes.",
            param_hint="--memory-mode",
        ) from None
    _check_minutes(minutes, "--memory-mode")
    # A user-defined 0 means the same thing "persistent" does: hold the models forever.
    return minutes


@click.command()
@click.option(
    "--model",
    default=DEFAULT_FLORENCE2_MODEL,
    show_default=True,
    help="Florence-2 model behind dense_region_caption, process, counting on flat images, and fallbacks.",
)
@click.option(
    "--caption-model",
    type=click.Choice(CAPTION_MODELS),
    default=CAPTION_MODELS[0],
    show_default=True,
    help=(
        "Captioner behind `caption`'s default: 'lfm-onnx' (LFM2.5-VL-3B on ONNX Runtime, ~11 s, ~6.3 GB download, "
        "names more of an image) or 'florence2' (the --model Florence-2, ~7 s)."
    ),
)
@click.option(
    "--vqa-model",
    type=click.Choice(VQA_MODELS),
    default=VQA_MODELS[0],
    show_default=True,
    help=(
        "Answerer behind `query_image`: 'lfm-onnx' (the same LFM2.5-VL-3B ONNX model as the default caption, one "
        "loaded copy; ~5 s, more answers right) or 'moondream' (Moondream2, ~10 s). Moondream2 still backs "
        "measure_framing's hints either way."
    ),
)
@click.option(
    "--moondream-model",
    default=DEFAULT_MOONDREAM_MODEL,
    show_default=True,
    help=(
        "Moondream2 model behind measure_framing's hints, and query_image with --vqa-model moondream. Python code in this repository runs on "
        "your computer, so name only one you trust."
    ),
)
@click.option(
    "--moondream-revision",
    default=DEFAULT_MOONDREAM_REVISION,
    show_default=True,
    help="Revision of the Moondream2 model to load.",
)
@click.option(
    "--sam2-model",
    default=DEFAULT_SAM2_MODEL,
    show_default=True,
    help="SAM2 model behind spatial_relations, segment, masks and cutouts.",
)
@click.option(
    "--aesthetic-model",
    default=DEFAULT_AESTHETIC_MODEL,
    show_default=True,
    help="CLIP model behind score_aesthetics, measure_framing, classify_image and caption's image type.",
)
@click.option(
    "--grounding-dino-model",
    default=DEFAULT_GROUNDING_DINO_MODEL,
    show_default=True,
    help="Grounding DINO model behind count_objects on photos and spatial_relations.",
)
@click.option(
    "--ocr-languages",
    multiple=True,
    default=("en",),
    show_default=True,
    help="OCR languages, repeatable (e.g. --ocr-languages de --ocr-languages en), EasyOCR's codes. "
    "Languages PP-OCRv6 covers (most Latin-script languages, ch_sim, ch_tra, ja) read with it: on "
    "non-English pages it found 83.7% of lines to EasyOCR's 61.2%, though the sharpened and LFM "
    "second readings and tables stay English-only. A set with any other language (ko, ru, el, ar, "
    "hi, ...) switches `ocr` to EasyOCR, which loads one recognition model per language.",
)
@click.option(
    "--memory-mode",
    default=DEFAULT_MEMORY_MODE,
    show_default=True,
    metavar="MODE",
    help=(
        "How long models stay in memory after their last use, trading memory against speed. "
        "'aggressive' releases after 5 minutes idle (lowest memory); 'standard' after 10 minutes; "
        "'persistent' never releases on a timer (fastest, highest memory; idle models still make way "
        "when memory runs short). Any number of minutes also works, "
        "e.g. '30' or '2.5'. Models always reload automatically on the next request, so no mode can "
        "lose work -- only time."
    ),
)
@click.option(
    "--idle-timeout",
    type=float,
    default=None,
    metavar="MINUTES",
    help=(
        "Deprecated alias for --memory-mode expressed in minutes; overrides it when given. "
        "0 keeps the models loaded for the lifetime of the server."
    ),
)
@click.option(
    "--memory-budget",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    metavar="GB",
    help=(
        "Cap on the total size of loaded models, in GB: before a load, idle models are released "
        "to stay under it, the least recently used first and the slowest to reload last where possible. "
        "Unset by default. Independently of this, idle models are "
        "always released when a load would not fit in free memory, and a load that cannot fit at all "
        "returns a tool error instead of crashing the server."
    ),
)
@click.option(
    "--memory-reserve",
    type=click.FloatRange(min=0),
    default=MEMORY_RESERVE_GB,
    show_default=True,
    metavar="GB",
    help=(
        "Free memory, in GB, every model load and heavy call must leave for everything else on the machine. "
        "Raise it if other programs need room; a load or call that cannot leave this much free after idle "
        "models are released is refused with a tool error."
    ),
)
@click.option(
    "--device",
    default=None,
    help=(
        "Device for the PyTorch models, e.g. 'cpu', 'cuda', 'cuda:1', 'mps'. "
        "Auto-detected (MPS, then CUDA, then CPU) when unset -- set this to pin the server to a "
        "specific accelerator, force CPU on a shared GPU box, or target a non-default GPU index. "
        "Some models always use the CPU: the ONNX ones (default LFM2.5-VL, PP-OCRv6, MUSIQ), LFM3-VL, DPT-Hybrid, "
        "ViTMatte, Table Transformer and Heron."
    ),
)
@click.option(
    "--allow-urls",
    is_flag=True,
    default=False,
    envvar=ALLOW_URLS_ENV,
    show_envvar=True,
    help=(
        "Let tools open images and PDFs from public http(s) URLs. Off by default: the server opens only files on "
        "this computer. The assistant picks the URLs, so a page or document it reads could steer it to one."
    ),
)
@click.option(
    "--allow-local-network",
    is_flag=True,
    default=False,
    envvar=ALLOW_LOCAL_NETWORK_ENV,
    show_envvar=True,
    help=(
        "Let tools open images and PDFs from your local network: Windows shares (\\\\server\\share) and http(s) URLs of "
        "devices on it, including web services on this computer. Off by default. Only for networks you trust: "
        "Windows signs in to a share with your account. Drives mapped to a letter work without it."
    ),
)
@click.option(
    "--transport",
    type=click.Choice(["stdio", "streamable-http"]),
    default="stdio",
    show_default=True,
    help=(
        "'stdio' (the default) is one server per client: the client starts it and talks over a pipe. "
        "'streamable-http' runs one long-lived server that several MCP clients connect to by URL "
        "(http://HOST:PORT/mcp), so they share one copy of each model and one memory manager instead of "
        "each loading their own. Start it yourself (e.g. at logon); clients do not."
    ),
)
@click.option(
    "--host",
    default=LOOPBACK_HOSTS[0],
    show_default=True,
    help=(
        "Address the streamable-http server listens on. Any but this computer's own (127.0.0.1) also needs "
        "--allow-remote."
    ),
)
@click.option(
    "--allow-remote",
    is_flag=True,
    help=(
        "Accept a --host other computers can reach. There is no password: anyone who can reach the port can make the "
        "server read any image or PDF this user can read. Only for a network that is yours alone."
    ),
)
@click.option(
    "--port",
    type=click.IntRange(1, 65535),
    default=DEFAULT_HTTP_PORT,
    show_default=True,
    help="Port the streamable-http server listens on.",
)
@click.version_option(package_name="fusion-vision-mcp")
def main(
    model: str,
    caption_model: str,
    vqa_model: str,
    moondream_model: str,
    moondream_revision: str,
    sam2_model: str,
    aesthetic_model: str,
    grounding_dino_model: str,
    ocr_languages: tuple[str, ...],
    memory_mode: str,
    idle_timeout: float | None,
    memory_budget: float | None,
    memory_reserve: float,
    device: str | None,
    allow_urls: bool,
    allow_local_network: bool,
    transport: Literal["stdio", "streamable-http"],
    host: str,
    allow_remote: bool,
    port: int,
) -> None:
    """
    A local MCP server for computer vision: OCR, captioning, visual question answering, detection, counting,
    spatial measurement and aesthetic scoring, on LFM2.5-VL, LFM3-VL, SAM 3, SAM2, Grounding DINO, Florence-2,
    Moondream2, PP-OCRv6, EasyOCR and CLIP.
    """
    logger = logging.getLogger(__name__)

    if transport != "stdio" and host not in LOOPBACK_HOSTS and not allow_remote:
        raise click.BadParameter(
            f"{host} can be reached from other computers, and the server has no authentication: anyone who reaches it "
            "can read any image or PDF you can. Use 127.0.0.1, or add --allow-remote if the network is yours alone.",
            param_hint="--host",
        )

    if idle_timeout is not None:
        _check_minutes(idle_timeout, "--idle-timeout")
    idle_minutes = float(idle_timeout) if idle_timeout is not None else resolve_memory_mode(memory_mode)

    s = server(
        SERVER_NAME,
        model,
        moondream_model_id=moondream_model,
        moondream_revision=moondream_revision,
        sam2_model_id=sam2_model,
        aesthetic_model_id=aesthetic_model,
        grounding_dino_model_id=grounding_dino_model,
        ocr_languages=ocr_languages,
        idle_timeout=idle_minutes * 60,
        device=device,
        caption_model=caption_model,
        vqa_model=vqa_model,
        memory_budget_gb=memory_budget,
        memory_reserve_gb=memory_reserve,
        allow_urls=allow_urls,
        allow_local_network=allow_local_network,
    )

    if idle_timeout is not None:
        logger.warning(f"--idle-timeout is the old name for --memory-mode; use --memory-mode {idle_timeout:g} instead")
    how_to_stop = "the client stops the server" if transport == "stdio" else "press Ctrl+C to stop"
    logger.info(f"Starting server with caption model {caption_model} and VQA model {vqa_model} ({how_to_stop})")
    if idle_minutes > 0:
        logger.info(f"Models will be released after {idle_minutes:g} minutes of inactivity")
    else:
        logger.info("Models will stay loaded for the lifetime of the server, unless memory runs short")
    if memory_budget is not None:
        logger.info(f"Loaded models are kept under a {memory_budget:g} GB budget")
    logger.info(access.current().describe())
    if transport == "stdio":
        # The SDK sends stray prints to stderr while it serves, but a buffered one would come out after it hands stdout
        # back at shutdown, and reach the client as a broken message.
        if isinstance(sys.stdout, io.TextIOWrapper):
            sys.stdout.reconfigure(line_buffering=True)
        s.run()
    else:
        if host not in LOOPBACK_HOSTS:
            # The SDK also only turns DNS-rebinding protection on by itself for loopback hosts.
            logger.warning(
                f"Listening on {host}, not loopback, with no authentication: anyone who can reach port {port} "
                "can make this server read any image file this user can read."
            )
        logger.info(f"Serving MCP over streamable HTTP at http://{host}:{port}/mcp")
        s.run("streamable-http", host=host, port=port)
    logger.info("Server has shut down")
