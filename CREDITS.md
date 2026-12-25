# Credits

FusionVisionMCP is written and maintained by [Whoawhen](https://github.com/Whoawhen). It is built on the work of others.

## Models

| Model | Publisher |
| --- | --- |
| [LFM2.5-VL-3B](https://huggingface.co/LiquidAI/LFM2.5-VL-3B-ONNX), [LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B-ONNX) | Liquid AI |
| [SAM 3](https://huggingface.co/facebook/sam3), [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-small), [DINOv2](https://huggingface.co/facebook/dinov2-large) | Meta |
| [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | IDEA Research |
| [Florence-2](https://huggingface.co/florence-community/Florence-2-large), [Table Transformer](https://huggingface.co/microsoft/table-transformer-detection) | Microsoft |
| [Moondream2](https://huggingface.co/vikhyatk/moondream2) | vikhyatk |
| [CLIP](https://huggingface.co/openai/clip-vit-large-patch14) | OpenAI, with LAION's aesthetic scoring head |
| [DPT-Hybrid](https://huggingface.co/Intel/dpt-hybrid-midas) | Intel |
| [Heron](https://huggingface.co/docling-project/docling-layout-heron) | IBM, Docling project |
| [ViTMatte](https://huggingface.co/hustvl/vitmatte-small-composition-1k) | hustvl |
| [Image quality models](https://huggingface.co/86Cao/IQA-ONNX-Models) | 86Cao |
| PP-OCRv6 | PaddleOCR |

## Software

RapidOCR, EasyOCR, img2table, OpenCV, PyTorch, ONNX Runtime, Hugging Face Transformers and the MCP Python SDK.

## Code from other projects

**[mcp-florence2](https://github.com/jkawamoto/mcp-florence2)** by Junpei Kawamoto (MIT, Copyright (c) 2025-2026 Junpei
Kawamoto): the Florence-2 server this project started from. Parts of `florence2.py` and `__main__.py`, the idle-loading
pattern in `idle.py`, and the test files `sample.jpg` and `sample.pdf` come from it.
