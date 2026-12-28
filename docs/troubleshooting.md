# Troubleshooting

Start with `server_status` (ask your assistant to call it). It loads no models and shows what the server holds, how
much memory is free, and every recent load, release and refusal with its reason.

- [Install](#install)
- [Connecting](#connecting)
- [Slow or refused calls](#slow-or-refused-calls)
- [URLs and network shares are refused](#urls-and-network-shares-are-refused)
- [A file is refused as unreadable or too large](#a-file-is-refused-as-unreadable-or-too-large)
- [SAM 3 access](#sam-3-access)
- [Results that look wrong](#results-that-look-wrong)
- [For contributors](#for-contributors)

## Install

**Models never load, or the server errors on its first tool call mentioning `torch`.** The install named neither
`--extra cpu` nor `--extra cu130`, so PyTorch was never installed. Re-run:

```bash
uv sync --extra cpu --extra ocr-specialist --extra iqa
```

**Installed with `pip`.** PyTorch's CPU build comes from PyTorch's own package index, set in `pyproject.toml` under
`[tool.uv.sources]`. `pip` ignores that setting and installs the default build, which on Linux pulls in about 2 GB
of unused NVIDIA libraries. Use `uv`.

**On Linux, `uv` downloads NVIDIA libraries after a CPU install.** A `uv run` without `--no-sync` reinstalls packages
without your extras, and PyTorch's default Linux build needs those libraries. Add `--no-sync` after `run` in your
client's config, then repeat the `uv sync` command above: it puts the CPU build back and removes them.

**`ImportError: libGL.so.1` on Linux.** Versions up to 0.9.4 installed an OpenCV build that needs a desktop graphics
library, so `ocr` and `caption` failed on servers without one. Update, then repeat the `uv sync` command.

**`DLL load failed` or `WinError 126` on Windows.** The Microsoft Visual C++ Redistributable is missing, and PyTorch,
ONNX Runtime and the OCR engine all need it. Install
[the x64 version](https://aka.ms/vs/17/release/vc_redist.x64.exe), then restart your client.

**`--extra cu130` installed, but the server runs on CPU.** Your driver must support CUDA 13. Check with `nvidia-smi`.
`--device cuda` pins the server to the GPU instead of auto-detecting.

**macOS has not been tested.** Use `--extra cpu`: it installs PyTorch's normal macOS build, and models that can will use
Apple Silicon (MPS). If that causes errors, add `--device cpu`. Without the `psutil` package the server cannot read free
memory on a Mac, so it cannot release or refuse models when memory runs short; `--memory-budget` still works. Reports of
what works are welcome.

## Connecting

**The client says the server failed to connect, or lists no fusionvision tools.**

1. Run the exact command from your config in a terminal, from a folder *other* than the checkout, with `--help`
   added:
   ```bash
   uv --directory /path/to/FusionVisionMCP run --no-sync fusion-vision-mcp --help
   ```
   If that fails, the path is wrong or the install is incomplete: `--no-sync` never installs anything, so run
   [the `uv sync` command](../README.md#2-install) first.
2. The usual cause is a config without `--directory`. Clients start servers from their own folder, so
   `uv run --no-sync fusion-vision-mcp` alone can't find the project.
3. On Windows, backslashes in JSON must be doubled (`C:\\AI\\FusionVisionMCP`), or use forward slashes.
4. Restart the client, or reload its MCP servers, after changing its config.

## Slow or refused calls

**The first call to a tool takes minutes, or the client times it out.** It is downloading that tool's weights
(several GB for `caption` and `query_image`), then loading them. Wait for it to finish and ask again: later calls take
seconds. If your client has a tool-call timeout, raise it for the first run.

**Calls get slow again after a break.** The model was released after the idle period set by `--memory-mode` and is
loading again. Use `--memory-mode persistent`, or a longer number of minutes, if you have the RAM.

**A call is refused with a memory error.** There wasn't room to load the model even after releasing idle ones.
`server_status` shows what was loaded and how much was free. Close other large programs, use
`--memory-mode aggressive`, or lower `--memory-reserve` (default 2 GB) if you're sure the rest of the machine can
spare it.

**Several clients each load their own models.** Each client starts its own server by default. Run one shared server
instead: [shared_server.md](shared_server.md).

## URLs and network shares are refused

The server opens only files on this computer unless it was started to allow more. Either save the image and use its
local path, or add the option the error names to the server's arguments in your client's config, then restart the client:

| The error mentions | It was asked to open | Add |
|---|---|---|
| `--allow-urls` | a website address | `--allow-urls` |
| `--allow-local-network` | a network share, a device on your network, or a program on this computer | `--allow-local-network` |

Read [what each one allows](../README.md#3-choose-what-it-may-open) first. To check what is on, ask your assistant to
call `server_status` and look at `image_sources`.

- **Both options are off after an update.** Versions up to v0.8.2 opened any URL. Now it has to be turned on.
- **`--allow-urls` is on, but an address on your own network is refused.** That needs `--allow-local-network`; the two
  are separate. A website that redirects to a local address is refused for the same reason.
- **A shared server (`--transport streamable-http`).** Add the option where that server is started, not in each client.

## A file is refused as unreadable or too large

- **"not a file this server can read".** Images must be PNG, JPEG, WebP, GIF, BMP, TIFF, AVIF or ICO. The content counts,
  not the file name. Convert HEIC, JPEG 2000, PSD, EPS and others first.
- **"more than 500 million pixels".** The PDF is too large to open at once. Ask for part of it, for example pages 1 to 50.
- **"at most 178 million pixels".** The image is too large. Save a smaller copy.

## SAM 3 access

`detect_objects` (and some checks in `count_objects` and `query_image`) use SAM 3, which Meta gates on Hugging Face.
Without access the server falls back to Grounding DINO on photos and Florence-2 on flat images. Those fallbacks are
much more likely to box something that isn't there. The result's `detector` field says which one ran.

To enable SAM 3:

1. Request access at [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3) and wait for approval.
2. Log in on the machine that runs the server: `uvx --from huggingface_hub hf auth login`, or set the
   `HF_TOKEN` environment variable in your MCP client's config.
3. Restart the server. It asks for SAM 3 once; if access is refused, it does not ask again until it restarts.
   `server_status` then shows SAM 3 as `unavailable`.

## Results that look wrong

**`ocr` returns nothing.** On an image with no text, that is the correct answer. On a busy photo it can also mean small
text was missed. Ask for a caption of that region (`caption(region=[x1, y1, x2, y2])`).

**`caption` misspells a name or brand.** The caption's prose describes text; it doesn't transcribe it. The
`Visible text: "..."` line at the end comes from `ocr` and is the one to trust.

**`query_image` says "yes" to something that isn't there.** Small vision models do this often. Pass
`verify_presence=true` on "Is there X?" questions to have the answer checked by the detectors.

**A count is far off on a crowd.** Read `crowd_range` (a low-high range that held the true count about 80% of the time
on tested crowds) instead of `count`.

**A count of 1 on something you expected many of.** The detector may have merged them. Compare
`count_agreement` and `silhouette.lobes`, or ask `query_image`.

Per-tool limits, with figures: [README_DETAILED.md](../README_DETAILED.md).

## For contributors

These only apply to working on the server from an editable install.

- **Reinstalling fails with "Access is denied" on Windows.** A running MCP client holds `fusion-vision-mcp.exe` open.
  Stop the clients' servers (or end the `fusion-vision-mcp` processes) first.
- **`uv tool install` gives two OpenCV builds.** `uv tool install` ignores `[tool.uv] override-dependencies`; pass
  `--overrides scripts/tool_overrides.txt`. Only `opencv_contrib_python_headless` should be in the tool's site-packages.
- **`ModuleNotFoundError: No module named '_libvips'`.** The `pyvips` dependency must read `pyvips[binary]`, which
  ships libvips inside the wheel.
- **Running the tests:** see [tests/README.md](../tests/README.md).
