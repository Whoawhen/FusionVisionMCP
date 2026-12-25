"""LiquidAI LFM3-VL-2B on ONNX Runtime (bundle `q8`, CPU): `count_objects`' box count since C1 (2026-11-27).

Ported verbatim from VisionBench at `d2a30f4`: the runtime (`benchmarks/lfm3_stage0.py`: `pick_token`,
`expand_image_tokens`, `strip_thinking`, `CachedDecoder`, `Lfm3OnnxRunner` with `share_kv=True`) and the system + user
generation loop (`benchmarks/plan_c0_controls.py::run_lfm3_prompt`). The decoding, the image-token cap and the prompts
are what the C1 gates measured; see `constants.LFM3_*`. Imported only inside its lazy factory in `app_lifespan`
(onnxruntime and transformers are imported inside `__init__`), so the package import stays torch-free.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL.Image import Image

from .constants import (
    COUNT_CROP_CHECK_ANSWER_TOKENS,
    COUNT_CROP_CHECK_IMAGE_TOKENS,
    COUNT_CROP_CHECK_SYSTEM_PROMPT,
    COUNT_CROP_CHECK_TEMPLATE,
    LFM3_BOX_MAX_ANSWER_TOKENS,
    LFM3_BOX_MAX_IMAGE_TOKENS,
    LFM3_BOX_SYSTEM_PROMPT,
    LFM3_BOX_USER_TEMPLATE,
    LFM3_DECODING,
    LFM3_MAX_GRID_SIDE,
    LFM3_ONNX_FILES,
    LFM3_ONNX_META_FILES,
    LFM3_ONNX_MODEL,
    LFM3_ONNX_REVISION,
    LFM3_ONNX_THREADS,
    VQA_SEED,
)

#: A capped thinking run's ceiling when no cap is given (Stage 0's `SAFETY_THINK_MAX`); unused with thinking off.
SAFETY_THINK_MAX = 1536

_ONNX_TYPE_TO_NUMPY: dict[str, Any] = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
}


def pick_token(
    logits: np.ndarray,
    seen: np.ndarray,
    decoding: dict[str, float],
    rng: np.random.Generator,
) -> int:
    """One sampling step: repetition penalty, temperature, top_k, top_p, min_p."""
    scores = logits.astype(np.float64, copy=True)
    pen = float(decoding.get("repeat_penalty", 1.0))
    if pen != 1.0 and seen.size:
        s = scores[seen]
        scores[seen] = np.where(s > 0, s / pen, s * pen)

    temp = float(decoding.get("temperature", 1.0))
    if temp == 0.0:
        return int(scores.argmax())
    scores /= temp

    top_k = int(decoding.get("top_k", 0) or 0)
    if 0 < top_k < len(scores):
        cand_idx = np.argpartition(scores, -top_k)[-top_k:]
        cand_scores = scores[cand_idx]
    else:
        cand_idx = None
        cand_scores = scores

    p = np.exp(cand_scores - cand_scores.max())
    p /= p.sum()

    top_p = float(decoding.get("top_p", 1.0))
    if 0.0 < top_p < 1.0:
        order = np.argsort(-p)
        cdf = np.cumsum(p[order])
        keep_n = max(1, int(np.searchsorted(cdf, top_p, side="left")) + 1)
        keep_mask = np.zeros_like(p, dtype=bool)
        keep_mask[order[:keep_n]] = True
        p = np.where(keep_mask, p, 0.0)
        p /= p.sum()

    min_p = float(decoding.get("min_p", 0.0))
    if min_p > 0.0:
        p = np.where(p >= min_p * p.max(), p, 0.0)
        p /= p.sum()

    choice = int(rng.choice(len(p), p=p))
    return int(cand_idx[choice]) if cand_idx is not None else choice


def expand_image_tokens(ids: list[int], grids: np.ndarray, image_token_id: int, merge: int) -> list[int]:
    """Expand each `<|image|>` placeholder to `grid_h * grid_w // merge**2` tokens."""
    counts = [int(np.prod(grid)) // (merge**2) for grid in grids]
    if ids.count(image_token_id) != len(counts):
        raise ValueError(f"prompt has {ids.count(image_token_id)} image tokens, got {len(counts)} grids")
    out: list[int] = []
    idx = 0
    for tok in ids:
        if tok == image_token_id:
            out.extend([image_token_id] * counts[idx])
            idx += 1
        else:
            out.append(tok)
    return out


_THINK_PAIR_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def strip_thinking(raw_text: str) -> tuple[str, str, bool]:
    """Return `(answer, think_text, leaked_think)` after stripping `<think>...</think>` blocks."""
    thinks = [m.group(1).strip() for m in _THINK_PAIR_RE.finditer(raw_text)]
    cleaned = _THINK_PAIR_RE.sub("", raw_text)
    if "</think>" in cleaned and "<think>" not in cleaned:
        before, after = cleaned.rsplit("</think>", 1)
        if before.strip():
            thinks.append(before.strip())
        cleaned = after
    if "<think>" in cleaned:
        before, after = cleaned.split("<think>", 1)
        thinks.append(after.strip())
        cleaned = before
        return cleaned.strip(), "\n".join(t for t in thinks if t), True
    return cleaned.strip(), "\n".join(t for t in thinks if t), bool(thinks)


def _cache_input_name(output_name: str) -> str | None:
    if output_name.startswith("present_conv."):
        return output_name.replace("present_conv.", "past_conv.", 1)
    if output_name.startswith("present."):
        return output_name.replace("present.", "past_key_values.", 1)
    return None


def _initialize_cache(session: Any) -> dict[str, np.ndarray]:
    cache: dict[str, np.ndarray] = {}
    for inp in session.get_inputs():
        if not inp.name.startswith("past"):
            continue
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        for i, d in enumerate(inp.shape):
            if isinstance(d, str) and "sequence" in d.lower():
                shape[i] = 0
        shape[0] = 1
        dtype = _ONNX_TYPE_TO_NUMPY.get(inp.type, np.float32)
        cache[inp.name] = np.zeros(shape, dtype=dtype)
    return cache


class CachedDecoder:
    """One generation session over an LFM3 ONNX decoder using ORT IO binding."""

    def __init__(self, session: Any, capacity: int | None = None) -> None:
        import onnxruntime as ort

        self.session = session
        self.capacity = capacity
        self.outputs = [o.name for o in session.get_outputs()]
        self.inputs = {i.name for i in session.get_inputs()}
        self.cache: dict[str, Any] = {}
        self.shared: set[str] = set()
        for name, arr in _initialize_cache(session).items():
            is_kv = name.startswith("past_key_values.")
            if is_kv and capacity is not None:
                arr = np.zeros((*arr.shape[:2], capacity, arr.shape[3]), dtype=arr.dtype)
                self.shared.add(name)
            self.cache[name] = ort.OrtValue.ortvalue_from_numpy(arr, "cpu", 0)
        self.past = 0

    def step(self, ids: list[int], **inputs: np.ndarray) -> np.ndarray:
        n = len(ids)
        if self.capacity is not None and self.past + n > self.capacity:
            raise ValueError(f"{self.past + n} tokens exceed cache capacity {self.capacity}")
        binding = self.session.io_binding()
        binding.bind_cpu_input("input_ids", np.array([ids], dtype=np.int64))
        binding.bind_cpu_input("attention_mask", np.ones((1, self.past + n), dtype=np.int64))
        binding.bind_cpu_input("position_ids", np.arange(self.past, self.past + n, dtype=np.int64)[None, :])
        for name, value in inputs.items():
            if name in self.inputs:
                binding.bind_cpu_input(name, value)
        for name, ort_val in self.cache.items():
            binding.bind_ortvalue_input(name, ort_val)
        for name in self.outputs:
            past_name = _cache_input_name(name)
            # A shared slot is written in place; any other is a new array, put in the cache after the run.
            if past_name in self.shared:
                binding.bind_ortvalue_output(name, self.cache[past_name])
            else:
                binding.bind_output(name, "cpu")
        self.session.run_with_iobinding(binding)
        values = binding.get_outputs()
        out_map = dict(zip(self.outputs, values, strict=True))
        for name, val in out_map.items():
            past_name = _cache_input_name(name)
            if past_name in self.cache and past_name not in self.shared:
                self.cache[past_name] = val
        self.past += n
        return np.asarray(out_map["logits"].numpy())


def _download() -> Path:
    from huggingface_hub import snapshot_download

    patterns = [*LFM3_ONNX_META_FILES, *(f + "*" for f in LFM3_ONNX_FILES.values())]
    return Path(snapshot_download(LFM3_ONNX_MODEL, revision=LFM3_ONNX_REVISION, allow_patterns=patterns))


def _load_image_processor(root: Path) -> Any:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    cfg = json.loads((root / "processor_config.json").read_text(encoding="utf-8"))["image_processor"]
    cfg.pop("image_processor_type", None)
    cfg.pop("auto_map", None)
    return Qwen2VLImageProcessor(**cfg)


def _load_tokenizer(root: Path) -> Any:
    from transformers import AutoTokenizer, PretrainedConfig

    return AutoTokenizer.from_pretrained(str(root), config=PretrainedConfig())


class Lfm3OnnxBoxCounter:
    """LFM3-VL-2B ONNX (q8) on CPU, asked for boxes of one named object (`box_reply`)."""

    def __init__(self, threads: int = LFM3_ONNX_THREADS, parallel_load: bool = True) -> None:
        import onnxruntime as ort

        self.share_kv = True
        self.root = _download()
        self.config = json.loads((self.root / "config.json").read_text(encoding="utf-8"))

        self.merge = int(self.config["vision_config"]["spatial_merge_size"])
        self.hidden_size = int(self.config["text_config"]["hidden_size"])
        self.image_token_id = int(self.config["image_token_id"])

        def options() -> Any:
            opts = ort.SessionOptions()
            opts.add_session_config_entry("session.set_denormal_as_zero", "1")
            # Speed plan M2 (2026-12-16, VisionBench `speed_m2_ort_memory.py`): no memory-pattern planning. 20/20 box
            # replies identical, resident 4.74 -> 3.96 GB, peak 5.4 -> 4.5 GB, median call x0.99. (On LFM2.5-VL ONNX
            # it saved nothing, so that wrapper keeps the default.)
            opts.enable_mem_pattern = False
            if threads > 0:
                opts.intra_op_num_threads = min(threads, os.cpu_count() or threads)
            return opts

        def session(key: str) -> Any:
            return ort.InferenceSession(
                str(self.root / LFM3_ONNX_FILES[key]), options(), providers=["CPUExecutionProvider"]
            )

        if parallel_load:
            # NEXT_GEN plan R2 (VisionBench `speed_r2_lfm3_parallel_load.py`, 2026-12-22): the two sessions, the
            # tokenizer (the long pole, ~3.5 s) and the image processor build side by side: load 7.02 -> 3.64 s on
            # warm files. `.result()` re-raises a failed build's own exception, as the serial build would.
            from concurrent.futures import ThreadPoolExecutor

            # The tokenizer and image processor import transformers on two worker threads. When LFM3 is a process's
            # first transformers user, those first imports race and one raises "cannot import name ... from partially
            # initialized module 'transformers.utils'" (found 2026-12-23 by a VisionBench screen; the server always
            # loads Grounding DINO or Florence-2 first). Importing it here, on this thread, first closes the race.
            import transformers  # noqa: F401

            with ThreadPoolExecutor(max_workers=4, thread_name_prefix="lfm3-onnx-load") as pool:
                decoder = pool.submit(session, "decoder")
                vision = pool.submit(session, "vision")
                tokenizer = pool.submit(_load_tokenizer, self.root)
                image_processor = pool.submit(_load_image_processor, self.root)
                self.tokenizer = tokenizer.result()
                self.image_processor = image_processor.result()
                self.vision = vision.result()
                self.decoder = decoder.result()
        else:
            self.tokenizer = _load_tokenizer(self.root)
            self.image_processor = _load_image_processor(self.root)
            self.vision = session("vision")
            self.decoder = session("decoder")
        self.shortest_edge = int(self.image_processor.size["shortest_edge"])
        self.pixels_per_token = (int(self.image_processor.patch_size) * self.merge) ** 2

        vis_in = self.vision.get_inputs()[0]
        self.vision_input_name = vis_in.name
        self.vision_dtype = _ONNX_TYPE_TO_NUMPY.get(vis_in.type, np.float32)

        dec_inputs = {i.name: i for i in self.decoder.get_inputs()}
        self.img_feat_dtype = _ONNX_TYPE_TO_NUMPY.get(dec_inputs["image_features"].type, np.float32)
        self.vid_feat_dtype = _ONNX_TYPE_TO_NUMPY.get(dec_inputs["video_features"].type, np.float32)

        self.eos_ids = {
            tok
            for tok in (
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
                self.config.get("eos_token_id"),
            )
            if isinstance(tok, int) and tok >= 0
        }
        self.close_think_ids = self.tokenizer.encode("</think>", add_special_tokens=False)
        self.close_inject_ids = self.tokenizer.encode("</think>\n", add_special_tokens=False)

    def encode_image(self, image: Image, max_image_tokens: int) -> tuple[np.ndarray, np.ndarray]:
        size = {"shortest_edge": self.shortest_edge, "longest_edge": max_image_tokens * self.pixels_per_token}
        out = self.image_processor(images=[image], return_tensors="np", size=size)
        pixel_values = out["pixel_values"].astype(self.vision_dtype, copy=False)
        grids = out["image_grid_thw"].astype(np.int64, copy=False)
        t, h, w = (int(v) for v in grids[0])
        if t != 1 or h % self.merge or w % self.merge or max(h, w) > LFM3_MAX_GRID_SIDE:
            raise ValueError(f"Unsupported grid {(t, h, w)} for merge={self.merge}")
        blocks = pixel_values.reshape(h // self.merge, w // self.merge, self.merge, self.merge, pixel_values.shape[-1])
        feats = self.vision.run(None, {self.vision_input_name: blocks})[0]
        return feats.astype(self.img_feat_dtype, copy=False), grids

    def _matches_close_think(self, generated: list[int], start_idx: int) -> bool:
        n = len(self.close_think_ids)
        if n and len(generated) - start_idx >= n and generated[-n:] == self.close_think_ids:
            return True
        if generated:
            tail = self.tokenizer.decode([generated[-1]], skip_special_tokens=False)
            if "</think>" in tail:
                return True
        return False

    def generate(
        self,
        image: Image,
        *,
        system_prompt: str,
        user_prompt: str,
        max_image_tokens: int,
        enable_thinking: bool,
        think_cap: int | None,
        max_answer_tokens: int,
        seed: int,
    ) -> dict[str, Any]:
        """One system + user request (VisionBench `run_lfm3_prompt`, verbatim)."""
        t0 = time.perf_counter()
        with image.convert("RGB") as rgb:
            image_features, grids = self.encode_image(rgb, max_image_tokens)

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_prompt}]},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=enable_thinking
        )
        raw_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        prompt_ids = expand_image_tokens(raw_ids, grids, self.image_token_id, self.merge)
        think_limit = (SAFETY_THINK_MAX if think_cap is None else think_cap) if enable_thinking else 0
        max_total_new = think_limit + len(self.close_inject_ids) + max_answer_tokens + 4
        capacity = len(prompt_ids) + max_total_new if self.share_kv else None
        decoder = CachedDecoder(self.decoder, capacity=capacity)

        no_img = np.zeros((0, self.hidden_size), dtype=self.img_feat_dtype)
        no_vid = np.zeros((0, self.hidden_size), dtype=self.vid_feat_dtype)
        keep_one = np.array([1], dtype=np.int64)
        rng = np.random.default_rng(seed)
        seen = np.unique(np.array(prompt_ids, dtype=np.int64))
        generated: list[int] = []

        # Only this first step gets the image; later steps pass empty features.
        logits = decoder.step(prompt_ids, image_features=image_features, video_features=no_vid, logits_to_keep=keep_one)
        in_think = enable_thinking
        think_tokens = 0
        answer_tokens = 0

        for _ in range(max_total_new):
            nxt = pick_token(logits[0, -1], seen, dict(LFM3_DECODING), rng)
            if nxt in self.eos_ids:
                break
            generated.append(nxt)
            seen = np.unique(np.append(seen, nxt))
            if in_think:
                think_tokens += 1
                if self._matches_close_think(generated, 0):
                    in_think = False
                elif think_tokens >= think_limit:
                    # Out of thinking tokens: add the closing-think tokens, so the answer starts now.
                    generated.extend(self.close_inject_ids)
                    seen = np.unique(np.append(seen, np.array(self.close_inject_ids, dtype=np.int64)))
                    in_think = False
                    logits = decoder.step(
                        [nxt, *self.close_inject_ids],
                        image_features=no_img,
                        video_features=no_vid,
                        logits_to_keep=keep_one,
                    )
                    continue
            else:
                answer_tokens += 1
                if answer_tokens >= max_answer_tokens:
                    break
            logits = decoder.step([nxt], image_features=no_img, video_features=no_vid, logits_to_keep=keep_one)

        raw_reply = self.tokenizer.decode(generated, skip_special_tokens=False)
        for eos_tok in ("<|im_end|>", "<|endoftext|>"):
            raw_reply = raw_reply.replace(eos_tok, "")
        answer, _think_text, has_think_tag = strip_thinking(raw_reply)
        return {
            "answer": answer,
            "hit_token_cap": answer_tokens >= max_answer_tokens,
            "leaked_think": (not enable_thinking) and has_think_tag,
            "seconds": round(time.perf_counter() - t0, 3),
        }

    def box_reply(self, image: Image, target: str) -> dict[str, Any]:
        """C1's box request for `target`, exactly as the gates sent it (`_run_lfm3_box_item`)."""
        return self.generate(
            image,
            system_prompt=LFM3_BOX_SYSTEM_PROMPT,
            user_prompt=LFM3_BOX_USER_TEMPLATE.format(target=target),
            max_image_tokens=LFM3_BOX_MAX_IMAGE_TOKENS,
            enable_thinking=False,
            think_cap=0,
            max_answer_tokens=LFM3_BOX_MAX_ANSWER_TOKENS,
            seed=VQA_SEED,
        )

    def crop_check_reply(self, crop: Image, name: str) -> dict[str, Any]:
        """C3's question about one cropped box, exactly as the gate sent it (VisionBench `step3_c3_gate._c3_step`)."""
        return self.generate(
            crop,
            system_prompt=COUNT_CROP_CHECK_SYSTEM_PROMPT,
            user_prompt=COUNT_CROP_CHECK_TEMPLATE.format(name=name),
            max_image_tokens=COUNT_CROP_CHECK_IMAGE_TOKENS,
            enable_thinking=False,
            think_cap=0,
            max_answer_tokens=COUNT_CROP_CHECK_ANSWER_TOKENS,
            seed=VQA_SEED,
        )
