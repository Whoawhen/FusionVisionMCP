"""VQA tools: `query_image`, `classify_image` (multiple choice) and the `batch_analyze_images` fan-out."""

import logging
import os
from typing import Annotated, Any

from mcp.server.mcpserver import Context, MCPServer
from pydantic import Field

from fusion_vision_mcp.analysis import (
    _dispatch,
    _vqa_consistency,
    _vqa_cross_check,
    answer_metadata,
    classify_pages,
    clean_labels,
    defect_probe_figures,
    defect_status,
    missing_argument,
    text_question_readings,
    vqa_answers,
)
from fusion_vision_mcp.analysis import (
    verify_presence as _verify_presence,
)
from fusion_vision_mcp.forensics import analyze_metadata_anomalies
from fusion_vision_mcp.images import get_images
from fusion_vision_mcp.inspection import Anomaly, Observation, analyze_inspection
from fusion_vision_mcp.install_advice import install_advice
from fusion_vision_mcp.params import MAX_QUESTION_CHARS, READ_ONLY, ImagePath, Operation, Pages, require_text
from fusion_vision_mcp.protocols import AppContext
from fusion_vision_mcp.vqa_confidence import answer_confidences

logger = logging.getLogger(__name__)


def register(mcp: MCPServer) -> None:
    @mcp.tool(annotations=READ_ONLY)
    def query_image(
        ctx: Context[AppContext],
        src: ImagePath,
        question: Annotated[
            str,
            Field(
                max_length=MAX_QUESTION_CHARS, description=("The question, in plain English. Ask one thing at a time.")
            ),
        ],
        check_consistency: Annotated[
            bool,
            Field(
                description=(
                    "When true, also ask a rephrased question and add `control_answer`, `consistent` and "
                    "`confidence` ('low' when the two disagree). A flagged answer was wrong 4.7x as often, but "
                    "only 31% of wrong answers are flagged, so an unflagged answer is not a checked one. A low "
                    "answer may add `cross_check`, a measurement from the tool that fits the question. Adds about "
                    "5 s."
                )
            ),
        ] = False,
        structured_analysis: Annotated[
            bool,
            Field(
                description=(
                    "When true, check for AI-generation defects instead: returns `answer`, `observations`, "
                    "`anomalies`, `defect_status` and `defect_probe_figures`. It scores each hand and face it "
                    "finds, reads generator signatures in the metadata, and lists text the OCR could barely read. "
                    'An anomaly means "look here", with a `box` you can pass to caption(region=...). The hand and '
                    "face check caught 45% of defective images and flagged 16% of clean ones, so neither result "
                    "is a verdict. `text_check` appears only when the text could not be checked. Not with "
                    "`check_consistency` or `verify_presence`. Extra arms and fused bodies are usually missed, and "
                    "missing metadata means "
                    "nothing."
                )
            ),
        ] = False,
        presence_check: Annotated[
            bool,
            Field(
                description=(
                    "Default true: before a What/Which/Who/Where question, check that the thing asked about is "
                    "there, so a question about something absent is answered 'there is none' (right 98% of the "
                    "time, 49% without it). It wrongly denies a real object in under 2% of cases. Adds about 4 s. "
                    "Set false for speed, or when a real object is described with a detail that may be wrong."
                )
            ),
        ] = True,
        verify_presence: Annotated[
            bool,
            Field(
                description=(
                    "When true, an 'Is/Are there X?' question answered yes is checked with `detect_objects` and "
                    "then `count_objects`; if neither finds X the answer becomes 'No.' and the model's own answer "
                    "is kept in `presence`. Wrong yes on absent things fell from 17.6% to 6.9%, and 99.6% of "
                    "present things were still found. Adds about 11 s to a yes. Measured on photos."
                )
            ),
        ] = False,
        include_context: Annotated[
            bool,
            Field(
                description=(
                    "When true, add `context_used`: what the model was given besides the image and question. "
                    "`route` is 'ocr_text' (with the exact text quoted), 'presence_check' (with its reply) or "
                    "'question_only'; `model` names the model. Use it to trace a surprising answer."
                )
            ),
        ] = False,
        confidence: Annotated[
            bool,
            Field(
                description=(
                    "Default true: add `answer_confidence` {probability, status, basis}. Not given with "
                    "structured_analysis, for the fallback model, or for an answer verify_presence overturned. "
                    "Adds no time."
                )
            ),
        ] = True,
        pages: Pages = None,
    ) -> list[Any]:
        """Ask a free-form question about an image. The answer is a small vision model's opinion, not a measurement.

        How far to trust it: right 94% on yes/no questions, 82% on colours, 75% on reading text, 81% on the rest.
        `answer_confidence.probability` is the calibrated chance that this answer is right; answers with `status: "confident"`
        were right 95% of the time, "uncertain" ones 79%.

        Use a measuring tool when one fits:
        - how many: `count_objects`. Touching or inside: `spatial_relations`. Where: `detect_objects`.
        - what the text says: `ocr`, which transcribes; this paraphrases.
        - options you can list: `classify_image`, which is faster and more accurate.
        - one small part of the image: `caption(region=...)`.

        Is something there at all? Set `verify_presence=true`. Without it, asked "is there a X?" about absent objects, it said
        yes 42% of the time on a hard set. Do not turn an open question into "is it X?": it agrees with a wrong suggestion
        about 1 time in 8.

        Returns per image: `answer` (free text), `kind`, `kind_reliability` (how often answers to that kind of question were
        right), `answer_confidence`, and a `note` when the answer is that there is none, or when the fallback model answered.
        About 5 s per question on CPU.
        """
        require_text(question, "question")
        unused = [
            name
            for name, given in (("check_consistency", check_consistency), ("verify_presence", verify_presence))
            if given
        ]
        if structured_analysis and unused:
            raise ValueError(
                f"structured_analysis does not run {' or '.join(unused)}: make a separate call without structured_analysis."
            )
        app = ctx.request_context.lifespan_context
        with get_images(src, pages) as images:
            # With check_consistency the control question asks the same thing, so both calls share one reading.
            control_question = f"Looking carefully at this image, answer precisely: {question}"
            readings = text_question_readings(app, images, question, *([control_question] if check_consistency else []))
            used: list[dict[str, Any]] = []
            signals: list[dict[str, Any]] = []
            answers = vqa_answers(
                app,
                images,
                question,
                ocr_readings=readings,
                presence_check=presence_check,
                context=used,
                signals=signals if confidence and not structured_analysis else None,
            )
            confs = answer_confidences(question, answers, signals)

            def _with_confidence(i: int, entry: dict[str, Any]) -> dict[str, Any]:
                return {**entry, "answer_confidence": confs[i]} if confs[i] is not None else entry

            def _with_context(i: int, entry: dict[str, Any]) -> dict[str, Any]:
                return {**entry, "context_used": used[i]} if include_context else entry

            if structured_analysis:
                results: list[dict[str, Any]] = []
                for image, answer in zip(images, answers, strict=True):
                    observations, anomalies = analyze_inspection(app, image, [answer])

                    # Metadata/EXIF forensics. A hit is strong evidence; an empty
                    # result means nothing either way -- see the function's docstring.
                    meta_anomalies = analyze_metadata_anomalies(image)
                    for ma in meta_anomalies:
                        obs = Observation(
                            claim=ma["claim"], source=ma["source"], corroborated=False, evidence=[ma["evidence"]]
                        )
                        anomalies.append(
                            Anomaly(
                                description="The image's metadata carries an image generator's signature.",
                                observations=[obs],
                            )
                        )

                    # Spec 20: Auto-check for generative text hallucinations. When it cannot run the caller is told:
                    # no anomaly must not read as "the text was checked".
                    text_check: dict[str, Any] = {}
                    try:
                        easyocr = app.ocr_specialist
                        crop_results = easyocr.readtext(image)
                        for r in crop_results:
                            if r["confidence"] < 0.20:
                                obs = Observation(
                                    claim=f"Text the OCR could barely read: '{r['text']}'",
                                    source="EasyOCR",
                                    corroborated=False,
                                    evidence=[
                                        f"OCR confidence {r['confidence']:.2f}, under 0.20.",
                                        f"Box: {r['box']}",
                                    ],
                                    box=[round(float(v)) for v in r["box"]],
                                    part="text",
                                )
                                anom = Anomaly(
                                    description=f"Flagged for a look: low-confidence text, possibly garbled: '{r['text']}'",
                                    observations=[obs],
                                    box=obs.box,
                                    part="text",
                                )
                                anomalies.append(anom)
                    except Exception as e:  # noqa: BLE001 - third-party OCR; logged, never fatal
                        logger.warning(f"Failed to run EasyOCR text hallucination check: {e}")
                        text_check = {"text_check": {"skipped": "The text in this image could not be checked."}}

                    results.append(
                        _with_context(
                            len(results),
                            {
                                "answer": answer,
                                "image_size": [image.width, image.height],
                                "observations": [o.as_dict() for o in observations],
                                "anomalies": [a.as_dict() for a in anomalies],
                                "defect_status": defect_status(anomalies),
                                "defect_probe_figures": defect_probe_figures(),
                                **text_check,
                            },
                        )
                    )
                return results

            # verify_presence (Q2-F): checked per image before anything is reported, so `answer` is the final one.
            checks: list[dict[str, Any] | None] = [None] * len(answers)
            if verify_presence:
                checks = [_verify_presence(app, image, question, a) for image, a in zip(images, answers, strict=True)]

            def _final(i: int, entry: dict[str, Any]) -> dict[str, Any]:
                c = checks[i]
                if c is None:
                    return _with_confidence(i, entry)
                out = {**entry, "answer": c["answer"], "presence": dict(c["presence"])}
                if c["answer"] == entry["answer"]:
                    out = _with_confidence(i, out)
                elif confs[i] is not None:
                    # The calibrator describes the model's answer, which the check replaced.
                    out["presence"]["model_answer_confidence"] = confs[i]
                if "control_answer" in entry and c["answer"] != entry["answer"]:
                    # The check overturned the model's yes: `consistent`/`confidence` describe the answer reported
                    # (re-judged against the control answer), and the model's own agreement moves into `presence`.
                    # Not measured together (Q2-F ran without check_consistency).
                    out["presence"]["model_consistency"] = {
                        "consistent": entry["consistent"],
                        "confidence": entry["confidence"],
                    }
                    rejudged = _vqa_consistency(c["answer"], entry["control_answer"], question)
                    out["consistent"], out["confidence"] = rejudged["consistent"], rejudged["confidence"]
                return out

            if not check_consistency:
                return [
                    _with_context(i, _final(i, {"answer": a, **answer_metadata(question, a, used[i])}))
                    for i, a in enumerate(answers)
                ]

            # A rephrasing a genuinely-looking model answers with the same substance,
            # but a model defaulting to a flat answer returns the same short default to.
            # Routed as the question it rephrases, so a text lookup's control gets the same OCR reading (Wave 0A fix).
            control_answers = vqa_answers(app, images, control_question, ocr_readings=readings, route_as=question)

            results = []
            for i, (image, answer, control_answer) in enumerate(zip(images, answers, control_answers, strict=True)):
                entry = {
                    **_vqa_consistency(answer, control_answer, question),
                    **answer_metadata(question, answer, used[i]),
                }
                # When the VQA judgment is unreliable, route to the measurement that
                # actually answers the question (measure, don't judge): classify the
                # question's wording and, if a measurable category applies and the
                # object names parse, run that tool's measurement and attach it. The
                # cross-check is omitted (not guessed) when no measurement applies.
                if entry["confidence"] == "low":
                    cross = _vqa_cross_check(app, image, question)
                    if cross is not None:
                        entry["cross_check"] = cross
                results.append(_with_context(i, _final(i, entry)))
            return results

    @mcp.tool(annotations=READ_ONLY)
    def classify_image(
        ctx: Context[AppContext],
        src: ImagePath,
        labels: Annotated[
            list[str],
            Field(
                description=(
                    "The possible answers as short names, 2 to 200: 'red fox', 'coyote', 'something else'. Each "
                    "is scored as 'a photo of {label}'. One of them is always picked, so include a catch-all if "
                    "none may fit."
                )
            ),
        ],
        pages: Pages = None,
    ) -> list[dict[str, Any]]:
        """Pick which of your labels an image shows, with a probability for each. Use it whenever you can list the possible
        answers: species, landmark, art style, photo or screenshot or chart.

        How far to trust it: about 80% right on everyday photos and 98% on well-known species, landmarks and art styles. At
        probability 0.5 or more it was right about 83% of the time on everyday photos.

        It always returns one of your labels, even when none fits, so add a catch-all like "something else". It cannot answer
        "what is this?": use `caption` or `query_image`.

        Returns per image: `label` (the top pick), its `probability`, and `ranking`, every label with its probability, highest
        first. Under 1 s per image.
        """
        app = ctx.request_context.lifespan_context
        names = clean_labels(labels)
        with get_images(src, pages) as images:
            return classify_pages(app, images, names)

    @mcp.tool(annotations=READ_ONLY)
    def batch_analyze_images(
        ctx: Context[AppContext],
        srcs: Annotated[
            list[os.PathLike[str] | str],
            Field(description=("Paths of the local images to process (URLs only if the server allows them).")),
        ],
        operation: Operation,
        question: Annotated[
            str,
            Field(max_length=MAX_QUESTION_CHARS, description=("The question, required when operation is 'query'.")),
        ] = "",
        object_name: Annotated[
            str, Field(description=("The object's name, required when operation is 'detect' or 'count'."))
        ] = "",
        pages: Pages = None,
    ) -> list[dict[str, Any]]:
        """Run one operation over many images in a single call: `caption`, `ocr`, `detect`, `count`, `dense_caption` or `query`.

        Each image gets what the matching tool returns at its default settings (`count` without `silhouette`), with the same
        reliability; none of the optional arguments are available. For one image, or for an option, call that tool directly.

        Returns one entry per image in the order given: {src, success, result}, or {src, success: false, error} when that
        image failed. A failure does not stop the rest. The time is the tool's time for each image.
        """
        # The same for every image, so no file is opened for it. Still one entry per image, as the result promises.
        if missing := missing_argument(operation, question=question, object_name=object_name):
            return [{"src": str(src), "success": False, "error": missing} for src in srcs]

        results = []
        for src in srcs:
            try:
                with get_images(src, pages) as images:
                    result = _dispatch(
                        ctx.request_context.lifespan_context,
                        operation,
                        images,
                        question=question,
                        object_name=object_name,
                    )
                results.append({"src": str(src), "success": True, "result": result})
            except Exception as e:  # noqa: BLE001 - reported per-image, batch must continue
                results.append({"src": str(src), "success": False, "error": install_advice(e) or str(e)})
        return results
