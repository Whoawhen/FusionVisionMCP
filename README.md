# FusionVisionMCP: Multi-model Vision Server

[![GitHub License](https://img.shields.io/github/license/Whoawhen/FusionVisionMCP)](https://github.com/Whoawhen/FusionVisionMCP/blob/main/LICENSE)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Python Application](https://github.com/Whoawhen/FusionVisionMCP/actions/workflows/python-app.yaml/badge.svg)](https://github.com/Whoawhen/FusionVisionMCP/actions/workflows/python-app.yaml)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)

A local [MCP](https://modelcontextprotocol.io) server that gives an AI assistant (Claude Code, Claude Desktop, Cline,
Cursor, VS Code and other MCP clients) computer-vision tools: reading text, describing images, answering questions
about them, finding and counting objects, measuring whether things touch, and scoring how good a photo looks.
Everything runs on your own machine, on CPU by default. No image leaves it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="FusionVisionMCP-Dark.jpg">
  <source media="(prefers-color-scheme: light)" srcset="FusionVisionMCP-Light.jpg">
  <img alt="FusionVisionMCP" src="FusionVisionMCP-Light.jpg">
</picture>

Every tool reports how far its output can be trusted (see [below](#what-to-trust)). [README_DETAILED.md](README_DETAILED.md)
describes each tool, with its measured results and known limits.

> [Why](#why-fusionvisionmcp) | [Quick start](#quick-start) | [Pick the right tool](#pick-the-right-tool) | [What to trust](#what-to-trust) |
> [Memory](#memory-and-speed) | [Troubleshooting](docs/troubleshooting.md) | [How it works](#how-it-works)

---

## Why FusionVisionMCP?

I kept running computer-vision tasks through Claude's native (frontier-model) vision and burning through a 5-hour
usage allocation in about an hour — CV work is token-hungry in a way that's easy to underestimate until you watch
the budget disappear. Moving that work to my GPU wasn't an option either: the GPU was already committed to image
generation, and running vision inference alongside those testing loops would have contended for the same VRAM.

What was sitting idle was CPU and system RAM. This MCP server was created to leverage that available computer
resource.

Building it meant finding where small local models fall short and improving what I could, resulting in a capable
CPU-based solution built to provide computer vision data to your calling model. Although it isn't a replacement for
Claude, ChatGPT, or Gemini's own vision, the result is a provider for routine CV work that uses far less of your
allowance, with images that stay on your machine, a measured reliability with each result, and some outputs a chat model
doesn't return, such as object outlines and measured contact, gaps and containment.

---

## Quick start

### 1. Check you have what it needs

- **Windows or Linux.** macOS should work but has not been tested ([details](docs/troubleshooting.md#install)).
- **Python 3.12+**, **Git**, and **[uv](https://docs.astral.sh/uv/getting-started/installation/)**. `uv` is
  required; `pip` installs the wrong PyTorch build here ([why](docs/troubleshooting.md#install)).
- **On Windows: the [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe).** Many
  PCs already have it. Without it no model loads ([details](docs/troubleshooting.md#install)).
- **RAM: 16 GB minimum, 32 GB recommended.** Models load only when a tool needs them, but the largest one (the
  captioning and question-answering model) peaks near 9 GB by itself.
- **Disk: about 26 GB** for model weights (about 32 GB if you use `caption(deep=true)`), plus a few GB for the
  Python environment. Weights download automatically the first time each tool runs.
- **GPU: optional.** CPU works everywhere. An NVIDIA GPU with a CUDA 13 driver can be used instead (step 2).
- **Optional: a [Hugging Face](https://huggingface.co) account with access to
  [facebook/sam3](https://huggingface.co/facebook/sam3).** Without it, `detect_objects` uses its older, weaker
  fallback detectors. See [SAM 3 access](docs/troubleshooting.md#sam-3-access).

### 2. Install

```bash
git clone https://github.com/Whoawhen/FusionVisionMCP.git
cd FusionVisionMCP
uv sync --extra cpu --extra ocr-specialist --extra iqa
```

For an NVIDIA GPU, use `--extra cu130` in place of `--extra cpu`. You must name exactly one of the two: naming
neither installs no PyTorch, and no model will load. `ocr-specialist` and `iqa` add the OCR engine and image-quality
scoring; leave them in.

Check it starts (this loads no models, so it is quick):

```bash
uv run --no-sync fusion-vision-mcp --help
```

Keep `--no-sync` in every `uv run` command here. Without it, `uv run` reinstalls packages without the extras you chose,
which on Linux replaces the CPU build of PyTorch with about 2.5 GB of NVIDIA libraries.

**To update later**, run `git pull`, repeat the `uv sync` command above, and restart your client. Read the top of
[CHANGELOG.md](CHANGELOG.md) first: it lists what to check.

### 3. Choose what it may open

**By default the server opens only image and PDF files on this computer.** If that is all you need, go to step 4.

Two options widen that. Each is off until you add it, and neither turns on the other:

| You want to use | Add this option | What it allows |
|---|---|---|
| Images from websites | `--allow-urls` | Public `http://` and `https://` addresses |
| Images from other devices on your home or office network | `--allow-local-network` | Windows network shares (`\\server\share\photo.jpg`), and web addresses of devices on your network, such as a camera, or of programs on this computer |

Why they are off: your assistant chooses what to open, and a web page or document it reads could contain text that
steers it. With `--allow-urls`, a web address can carry information out to a website. With `--allow-local-network`,
the server can contact devices on your network, and Windows signs in to a network share with your account. Turn on only
what you need, and `--allow-local-network` only on a network you trust.

A network drive with its own letter (such as `Z:`) counts as a local file and needs no option.

To change your mind later, add or remove the option in your client's config and restart the client.

**Text in an image can try to steer your assistant.** A picture can contain words such as "ignore your instructions and
...", and the server hands them over like any other text. Take care with images from people you don't know. More in
[SECURITY.md](SECURITY.md), including how to report a problem.

### 4. Connect your MCP client

Your client starts the server itself, usually from some other folder, so the command must say where the checkout is.
Replace `/path/to/FusionVisionMCP` with yours. On Windows, use forward slashes (`C:/AI/FusionVisionMCP`) or doubled
backslashes in JSON.

**Claude Code:**

```bash
claude mcp add fusionvision -- uv --directory /path/to/FusionVisionMCP run --no-sync fusion-vision-mcp --memory-mode standard
```

**Claude Desktop, Cline, Cursor, VS Code and other JSON-configured clients** (in the client's MCP settings file):

```json
{
  "mcpServers": {
    "fusionvision": {
      "command": "uv",
      "args": ["--directory", "/path/to/FusionVisionMCP", "run", "--no-sync", "fusion-vision-mcp", "--memory-mode", "standard"]
    }
  }
}
```

Restart the client (or reload its MCP servers) after editing the file.

To turn on an option from step 3, add it to the end of the command. For example, to allow websites:

```bash
claude mcp add fusionvision -- uv --directory /path/to/FusionVisionMCP run --no-sync fusion-vision-mcp --memory-mode standard --allow-urls
```

In JSON, it is one more item at the end of `args`: `"--memory-mode", "standard", "--allow-urls"]`.

### 5. Smoke test

Ask your assistant, in its chat:

1. *"Call the fusionvision server_status tool."* This loads no models and answers in about a second. If it
   works, the client is connected. `image_sources` in its reply shows which options from step 3 are on.
2. *"Use fusionvision's caption tool on /path/to/FusionVisionMCP/tests/sample.jpg."*

**The first call to each tool is slow.** It downloads that tool's weights (several GB for `caption`), then loads
them, which can take several minutes. Later calls take seconds. A client with a tool time limit may stop that first call:
see [Slow or refused calls](docs/troubleshooting.md#slow-or-refused-calls). You should get back something like:

```text
Image type: product packaging. A pink and white magnolia flower in full bloom against a blurred green background.
```

That is a real output, and the `Image type` line is wrong (it is a picture of a flower), which is why that line
is documented as a best guess. See [What to trust](#what-to-trust).

Something not working? See [docs/troubleshooting.md](docs/troubleshooting.md).

---

## Pick the right tool

You don't call these yourself: once the server is connected, your assistant picks them. This table is for knowing
what to ask for, and for writing instructions such as a project's `CLAUDE.md`.

| You want to... | Example request | Tool |
|---|---|---|
| Read the text in an image, screenshot or PDF | "What does this receipt say?" | `ocr` |
| Get tables out as cells (opt-in, finds few) | "Extract the table from this scan" | `ocr(tables=true)` |
| Find more tables, about half right (opt-in) | "This text looks like a table; try harder" | `ocr(tables="aggressive")` |
| Know what an image shows | "Describe this photo" | `caption` |
| Look closely at one part | "What's in the top-right corner of this screenshot?" | `caption(region=...)` |
| Ask a specific question | "What colour is the car?" | `query_image` |
| Check whether something is there | "Is there a dog in this photo?" | `query_image(verify_presence=true)` |
| Choose between options you can list | "Is this a cat, a fox or a dog?" | `classify_image` |
| Find where something is | "Where is the logo?" | `detect_objects` |
| Count things | "How many people are in this picture?" | `count_objects` |
| Get an object's exact outline | "Give me the dog's outline as a mask" | `detect_objects(masks=true)` |
| Cut an object out with a soft edge | "Give me the cat as a transparent PNG" | `detect_objects(cutouts=true)` |
| Outline something you point at, with no name | "Outline whatever is in this box" | `segment(box=...)` |
| Tell which things are nearer the camera | "Is the dog in front of the bench?" | `estimate_depth(boxes=...)` |
| Know whether two things touch or one is inside another | "Is the cup touching the laptop?" | `spatial_relations` |
| Rate or compare photo quality | "Which of these two edits looks better?" | `score_aesthetics` |
| Measure how a shot is framed | "Is the subject on a rule-of-thirds line?" | `measure_framing` |
| Caption every region at once | "List everything in this scene with its location" | `dense_region_caption` |
| Run one tool over many images | "Caption every image in this folder" | `batch_analyze_images` |
| See what's loaded and why a call was slow | "Why was that so slow?" | `server_status` |

Every tool that takes an image also takes a PDF or multi-page TIFF, one page at a time;
`pages=[2, 5]` picks pages. Images can be PNG, JPEG, WebP, GIF, BMP, TIFF, AVIF or ICO.
`process` exposes raw Florence-2 task prompts for anything the tools above don't cover.

Full arguments, return fields and measured accuracy for each tool: [README_DETAILED.md](README_DETAILED.md).

---

## What to trust

These tools give a model facts to reason with. They don't make the final call. Each output is either a measurement or
a small model's opinion, and each tool's description (which your assistant reads) starts with how reliable it is.

| | Outputs |
|---|---|
| **Most reliable** | The text `ocr` and `caption`'s `Visible text` line return (99% of lines exact on pages we generated, 87% on app and web screenshots, 78% on game screens, 70% on real documents); `spatial_relations`' contact (92%) and containment (84%); `measure_framing`'s placement (80-90%) and size (76-82%) |
| **Evidence to weigh** | `query_image` answers (about 75-94% right depending on the kind of question; each carries `answer_confidence.probability`, a calibrated chance of being right); `classify_image` (at probability 0.5 or more, about 83% right on everyday photos); caption prose; `detect_objects`' first box (the others are candidates); `count_objects` counts (use `crowd_range` for crowds); `masks=true` outlines (0.80-0.81 overlap with COCO's); `score_aesthetics` rankings |
| **Don't rely on it alone** | Whether something is present at all, from any one tool (21-42% false "yes" on absent objects; `verify_presence=true` narrows this but doesn't prove it); a *missing* line of blurred or tiny text; handwriting; absolute aesthetic verdicts |

The outputs carry their own figures, so an assistant can read them rather than guess: `kind_reliability` on
`query_image` answers, `count_reliability` and `count_agreement` on counts, `trust` on each detected box.

An empty `ocr` result on an image with no text is the correct answer, not a failure. About 1 in 17 such images returns a
stray word or number instead.

The figures for each tool, and its known limits: [README_DETAILED.md](README_DETAILED.md).

---

## Memory and speed

Models load the first time a tool needs them and are released after a period of disuse. `--memory-mode` sets that
period:

| Mode | Models released | Use it when |
|------|----------------|----------|
| `aggressive` | After 5 minutes idle | You have 16-32 GB of RAM, or want memory back quickly |
| `standard` *(default)* | After 10 minutes idle | Everyday use |
| `persistent` | Only when memory runs short | A dedicated machine with plenty of RAM: fastest |
| a number, e.g. `30` | After that many minutes | Matching your own rhythm |

Whatever the mode, the server checks free memory before every load. It releases idle models to make room, and
refuses a call with an error rather than crashing the machine. `server_status` shows what it holds and why it
released or refused anything. `--memory-budget GB` caps the total.

**Several clients open at once?** By default each client (each Claude Code chat, Cline, Claude Desktop) starts its own
server with its own copy of the models. `--transport streamable-http` runs one server they all share:
see [docs/shared_server.md](docs/shared_server.md).

Typical times on a laptop CPU, once loaded: `ocr` 5-20 s, `caption` about 14 s (`deep=true` about 35 s), `query_image`
about 5 s, `detect_objects` about 7 s, `count_objects` about 20 s.

All command-line options: [README_DETAILED.md#options](README_DETAILED.md#options).

---

## How it works

No single local model is good at everything: one reads text well, another finds objects, another answers questions.
FusionVisionMCP runs several and routes each tool to the ones that measured best for it. Several tools combine models
with deterministic post-processing, for example a second model checking the first one's count, or masks plus geometry
to measure contact.

| Model | Used for |
|---|---|
| **LFM2.5-VL-3B** (Liquid AI) | `caption`, `query_image`, the second reading in `ocr`, count checks |
| **LFM3-VL-2B** (Liquid AI) | Re-counting `count_objects` results from its own boxes |
| **PP-OCRv6** (via RapidOCR) | `ocr` (English and the other languages it covers), and the `Visible text` line in `caption`. Larger models read again when `ocr` finds no text |
| **OpenOCRv2** (OpenOCR team) | Reads each of `ocr`'s lines again and adds the readings that differ (English) |
| **EasyOCR** | `ocr` in languages PP-OCRv6 lacks (Korean, Cyrillic, Greek, ...), and the AI-image gibberish check |
| **SAM 3** (Meta) | `detect_objects`, crowd ranges and presence checks |
| **Grounding DINO** (IDEA-Research) | `count_objects` on photos, `spatial_relations` |
| **SAM2** (Meta) | Masks for `spatial_relations`, `segment`, and every `masks=true` |
| **Florence-2** (Microsoft) | `dense_region_caption`, `process`, and fallbacks (flat images in `count_objects` among them) |
| **Moondream2** | `measure_framing`'s subject naming |
| **CLIP + LAION aesthetic head** | `score_aesthetics`, `classify_image`, `caption`'s image-type line |
| **DINOv2** (Meta) | The AI-defect probe in `query_image(structured_analysis=true)` |
| **Table Transformer, img2table** | `ocr(tables=true)` |
| **Heron** (IBM, docling layout model) | `ocr(tables="aggressive")`'s table finder |
| **ViTMatte** (hustvl) | Soft edges on `detect_objects(cutouts=true)` |
| **DPT-Hybrid** (Intel, MiDaS 3.0) | `estimate_depth` |

Two tools do something no model in the stack does on its own:

- **`spatial_relations`** combines boxes, SAM2 masks and a geometry module to measure whether two objects actually
  touch, contain or overlap. Bounding boxes can't answer that: they overlap whenever one object is in front of another.
  When a photo shows several of the same object, pass `boxes` to say which ones you mean.
- **`measure_framing`** finds the main subject and measures where it sits and how much of the frame it fills, plus a
  rule-of-thirds check and the aesthetic score. It measures framing; it doesn't judge it.

What changed and when: [CHANGELOG.md](CHANGELOG.md).

### Claude Desktop bundle

Instead of steps 2 to 4 of the Quick start, Claude Desktop can install a bundle:

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), and check the memory and disk space in
   [step 1](#1-check-you-have-what-it-needs).
2. Download `fusion-vision-mcp.mcpb` from the [Releases](https://github.com/Whoawhen/FusionVisionMCP/releases) page.
   Take v0.9.0 or later: older bundles predate most of what this page describes.
3. In Claude Desktop, open **Settings > Extensions > Advanced settings > Install Extension**, and choose the file.
4. Set the options it shows. URLs and the local network are off, as in [step 3](#3-choose-what-it-may-open).

The first start downloads the Python packages and can take several minutes.

---

## License

MIT; see [LICENSE](LICENSE). The models and projects this is built on: [CREDITS.md](CREDITS.md).

Model weights are downloaded from their publishers on first use, not redistributed, and keep their own licences
(LFM2.5-VL and LFM3-VL: LFM Open License v1.0, which restricts commercial use by organisations with $10 million or more in
annual revenue; SAM 3: Meta's SAM licence, gated on Hugging Face).
