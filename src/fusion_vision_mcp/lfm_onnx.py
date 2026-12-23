"""LiquidAI LFM2.5-VL-3B on ONNX Runtime, the default `caption` since 2026-10-23 and `query_image` since 2026-10-24.

Runs as VisionBench `lfm_onnx.py` measured it (arm `single`): see DEFAULT_CAPTION_ONNX_MODEL in `constants` for the
numbers and why each setting is what it is. The export has no generation loop, so this is one: the image tokens from
the vision encoder (projector included, padding already removed) replace the prompt's <image> placeholders, as
transformers' `masked_scatter` does, and the q8 decoder runs on its own conv and KV state.

Wave 0B `S1` (2026-12-02, VisionBench `wave0b_s1_iobinding.py`): the state stays in ORT values between steps (IO
binding) and the sessions flush denormals to zero. Both gave byte-identical replies on 40 of 40 calls; the speed is
level (median 7.64 s before, 7.67 s with IO binding, 7.56 s with the flush too, a second load), not a measured gain.

Speed plan S3 (2026-12-16, VisionBench `speed_s3_lfm_encode_cache.py`): the vision encoder's output for the last image is
kept (`_features`), keyed by a digest of the exact processor tensors, as Wave 0B `S2` did for SAM 3, so a tool asking
LFM2.5 twice about one image encodes it once.
"""

import hashlib
import math
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL.Image import Image

from .constants import (
    CAPTION_MAX_NEW_TOKENS,
    CAPTION_ONNX_FILES,
    CAPTION_ONNX_THREADS,
    CAPTION_PROMPT,
    CAPTION_SEED,
    DEFAULT_CAPTION_ONNX_MODEL,
    DEFAULT_CAPTION_ONNX_REVISION,
    DEFAULT_DEEP_CAPTION_MODEL,
    DEFAULT_DEEP_CAPTION_REVISION,
    VQA_MAX_NEW_TOKENS,
    VQA_SEED,
)

#: The model card's text decoding, with llama.cpp's names as the gate ran it.
DECODING: dict[str, float] = {"temperature": 0.1, "min_p": 0.15, "repeat_penalty": 1.05}


def pick_token(logits: np.ndarray, seen: np.ndarray, decoding: dict[str, float], rng: np.random.Generator) -> int:
    """One sampling step, in transformers' order: repetition penalty over every id so far, temperature, min_p."""
    logits = logits.astype(np.float64)
    pen = decoding.get("repeat_penalty", 1.0)
    if pen != 1.0:
        s = logits[seen]
        logits[seen] = np.where(s > 0, s / pen, s * pen)
    temp = decoding.get("temperature", 1.0)
    if temp == 0:
        return int(logits.argmax())
    logits = logits / temp
    p = np.exp(logits - logits.max())
    p /= p.sum()
    min_p = decoding.get("min_p", 0.0)
    if min_p:
        p = np.where(p >= min_p * p.max(), p, 0.0)
        p /= p.sum()
    return int(rng.choice(len(p), p=p))


class LfmOnnxCaptioner:
    """Prose captions from LFM2.5-VL-3B (Liquid AI) on ONNX Runtime, CPU, one 256-token image each."""

    processor: Any

    def __init__(
        self,
        model_id: str = DEFAULT_CAPTION_ONNX_MODEL,
        revision: str = DEFAULT_CAPTION_ONNX_REVISION,
        seed: int = CAPTION_SEED,
        denormal_as_zero: bool = True,
        parallel_load: bool = True,
    ) -> None:
        import onnxruntime as ort

        self._ort = ort
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor

        root = Path(
            snapshot_download(
                model_id, revision=revision, allow_patterns=[f + "*" for f in CAPTION_ONNX_FILES.values()]
            )
        )

        def options() -> Any:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(CAPTION_ONNX_THREADS, os.cpu_count() or CAPTION_ONNX_THREADS)
            if denormal_as_zero:
                opts.add_session_config_entry("session.set_denormal_as_zero", "1")
            return opts

        def session(key: str) -> Any:
            return ort.InferenceSession(
                str(root / CAPTION_ONNX_FILES[key]), options(), providers=["CPUExecutionProvider"]
            )

        def processor() -> Any:
            # The base repo's processor and chat template (the ONNX repo is a transformers.js export), without tiling.
            return AutoProcessor.from_pretrained(
                DEFAULT_DEEP_CAPTION_MODEL, revision=DEFAULT_DEEP_CAPTION_REVISION, do_image_splitting=False
            )

        if parallel_load:
            # NEXT_GEN plan R2 (VisionBench `speed_r2_parallel_load.py`, 2026-12-22): ORT releases the GIL while it
            # builds a session, so the three sessions and the processor build side by side, the decoder (the long
            # pole) first: load 8.72 -> 5.16 s on warm files, peak 8.7 -> 8.8 GB by the memory table's rule, replies
            # 40/40 identical (`speed_r2_parity.py`). `.result()` re-raises a failed build's own exception, so the
            # fallback sees the same types as the serial build.
            from concurrent.futures import ThreadPoolExecutor

            order = ["decoder"] + [k for k in CAPTION_ONNX_FILES if k != "decoder"]
            with ThreadPoolExecutor(max_workers=len(order) + 1, thread_name_prefix="lfm-onnx-load") as pool:
                pending = {k: pool.submit(session, k) for k in order}
                pending_processor = pool.submit(processor)
                self.sessions = {k: pending[k].result() for k in CAPTION_ONNX_FILES}
                self.processor = pending_processor.result()
        else:
            self.sessions = {k: session(k) for k in CAPTION_ONNX_FILES}
            self.processor = processor()
        tok = self.processor.tokenizer
        self.image_token_id = tok.convert_tokens_to_ids("<image>")
        self.eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
        self.seed = seed
        self._embed_input = self.sessions["embed"].get_inputs()[0].name
        self._dec_inputs = [i.name for i in self.sessions["decoder"].get_inputs()]
        self._dec_outputs = [o.name for o in self.sessions["decoder"].get_outputs()]
        self._cache_lock = threading.Lock()
        self._cached: tuple[bytes, np.ndarray] | None = None

    def _features(self, inp: Any) -> np.ndarray:
        """The vision encoder's image tokens for the processor output `inp`, reused while the same pixels come back."""
        feeds: dict[str, np.ndarray] = {
            "pixel_values": np.ascontiguousarray(inp["pixel_values"], dtype=np.float32),
            "pixel_attention_mask": np.ascontiguousarray(inp["pixel_attention_mask"], dtype=np.int64),
            "spatial_shapes": np.ascontiguousarray(inp["spatial_shapes"], dtype=np.int64),
        }
        h = hashlib.blake2b(digest_size=16)
        for name, arr in feeds.items():
            h.update(f"{name}{arr.shape}".encode())
            h.update(arr.tobytes())
        key = h.digest()
        with self._cache_lock:
            if self._cached is not None and self._cached[0] == key:
                return self._cached[1]
        feats: np.ndarray = self.sessions["vision"].run(None, feeds)[0]
        feats.setflags(write=False)
        with self._cache_lock:
            self._cached = (key, feats)
        return feats

    def _embed(self, ids: np.ndarray) -> np.ndarray:
        out: np.ndarray = self.sessions["embed"].run(None, {self._embed_input: ids.astype(np.int64)})[0]
        return out

    def _empty_state(self) -> dict[str, Any]:
        """The decoder's conv and KV state before the first step, as ORT values (they stay ORT values between steps)."""
        state = {}
        for name in self._dec_inputs:
            if name.startswith("past_conv."):
                state[name] = self._ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 2048, 3), np.float32))
            elif name.startswith("past_key_values."):
                state[name] = self._ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 8, 0, 64), np.float32))
        return state

    def _step(self, embeds: np.ndarray, total: int, state: dict[str, Any]) -> np.ndarray:
        """One decoder run with IO binding: the state goes in and comes out as ORT values, never copied to numpy (Wave 0B
        `S1`; the export's KV cache grows each step, so it cannot be pre-allocated). Returns the last position's logits
        and replaces `state` with the new one."""
        binding = self.sessions["decoder"].io_binding()
        binding.bind_cpu_input("inputs_embeds", np.ascontiguousarray(embeds, dtype=np.float32))
        binding.bind_cpu_input("attention_mask", np.ones((1, total), np.int64))
        for name, value in state.items():
            binding.bind_ortvalue_input(name, value)
        for name in self._dec_outputs:
            binding.bind_output(name, "cpu")
        self.sessions["decoder"].run_with_iobinding(binding)
        res = dict(zip(self._dec_outputs, binding.get_outputs(), strict=True))
        for name in state:
            state[name] = res[name.replace("past_key_values.", "present.").replace("past_conv.", "present_conv.")]
        logits: np.ndarray = res["logits"].numpy()[0, -1]
        return logits

    def generate(
        self,
        image: Image,
        prompt: str,
        seed: int,
        max_new_tokens: int = CAPTION_MAX_NEW_TOKENS,
        probs: list[float] | None = None,
    ) -> str:
        """The reply to `prompt` about `image`, sampled with `seed`.

        `probs`, when a list is passed, gets each reply token's probability under the plain softmax of the raw logits
        (temperature 1, no penalty), read off the logits the step already computed; the sampling is unchanged
        (VisionBench `x1_token_confidence_screen.py`: 1,834 of 1,834 answers identical)."""
        conv = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        inp = self.processor.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="np"
        )
        ids = inp["input_ids"][0].astype(np.int64)
        feats = self._features(inp)
        embeds = self._embed(ids[None])
        slots = ids == self.image_token_id
        if int(slots.sum()) != feats.shape[0]:
            raise RuntimeError(f"{int(slots.sum())} image placeholders but {feats.shape[0]} image tokens")
        embeds[0, slots] = feats
        state = self._empty_state()
        rng = np.random.default_rng(seed)
        seen = list(ids)
        new: list[int] = []
        for _ in range(max_new_tokens):
            logits = self._step(embeds, len(seen), state)
            nxt = pick_token(logits, np.unique(np.array(seen)), DECODING, rng)
            if nxt in self.eos:
                break
            if probs is not None:
                z = logits.astype(np.float64)
                z -= z.max()
                probs.append(float(math.exp(z[nxt]) / np.exp(z).sum()))
            new.append(nxt)
            seen.append(nxt)
            embeds = self._embed(np.array([[nxt]]))
        return str(self.processor.decode(new, skip_special_tokens=True)).strip()

    def caption(self, images: list[Image]) -> list[str]:
        res = []
        for img in images:
            with img.convert("RGB") as rgb_img:
                res.append(self.generate(rgb_img, CAPTION_PROMPT, self.seed))
        return res

    def answer(
        self, images: list[Image], prompts: list[str], seed: int = VQA_SEED, max_new_tokens: int = VQA_MAX_NEW_TOKENS
    ) -> list[str]:
        """`query_image`'s answers: one reply per image to its prompt (`analysis.lfm_vqa_prompt` builds them)."""
        return [a for a, _ in self.answer_with_probs(images, prompts, seed, max_new_tokens)]

    def answer_with_probs(
        self, images: list[Image], prompts: list[str], seed: int = VQA_SEED, max_new_tokens: int = VQA_MAX_NEW_TOKENS
    ) -> list[tuple[str, list[float]]]:
        """`answer`, with each reply's token probabilities (`generate`'s `probs`) for `vqa_confidence`."""
        res = []
        for img, prompt in zip(images, prompts, strict=True):
            probs: list[float] = []
            with img.convert("RGB") as rgb_img:
                res.append((self.generate(rgb_img, prompt, seed, max_new_tokens, probs=probs), probs))
        return res
