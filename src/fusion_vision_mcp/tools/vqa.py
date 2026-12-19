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
    text_question_readings,
    vqa_answers,
)
from fusion_vision_mcp.analysis import (
    verify_presence as _verify_presence,
)
from fusion_vision_mcp.forensics import analyze_metadata_anomalies
from fusion_vision_mcp.images import get_images
from fusion_vision_mcp.inspection import Anomaly, Observation, analyze_inspection
from fusion_vision_mcp.params import ImagePath, Operation, Pages
from fusion_vision_mcp.protocols import AppContext
from fusion_vision_mcp.vqa_confidence import answer_confidence as _answer_confidence

logger = logging.getLogger(__name__)


def register(mcp: MCPServer) -> None:
    @mcp.tool()
    def query_image(
        ctx: Context[AppContext],
        src: ImagePath,
        question: Annotated[str, Field(description="A free-form question to ask about the image.")],
        check_consistency: Annotated[
            bool,
            Field(
                description=(
                    "When true, also ask a rephrased control question and report whether the "
                    "two answers agree; `confidence` is 'low' when they disagree, compared by the "
                    "question's kind (yes/no by polarity, 'how many' by number, absent vs present, "
                    "else shared words). On 917 questions (round 29, re-measured 2026-12-02 after a text "
                    "lookup's control got its OCR reading) it flagged 8.7% of answers, stayed quiet on "
                    "96.7% of right ones and caught 31% of wrong ones; a flagged answer was wrong 4.7x "
                    "as often as an unflagged one. A quiet answer is not a checked one: most "
                    "wrong answers are repeated by the control. On a question about an object that is "
                    "not there the flag carries no signal. An open-ended judgment question ('anything "
                    "wrong?') answered 'none' twice is also 'low'. "
                    "On a low-confidence answer it also routes to the measurement that actually "
                    "answers the question when one applies (spatial_relations for a "
                    "contact/containment question, count_objects for 'how many', ocr for a "
                    "text-reading question) and attaches it as `cross_check`. Default false returns "
                    "{answer, kind, kind_reliability, note?} per image; true adds "
                    "control_answer, consistent, confidence and cross_check? to the same dict."
                )
            ),
        ] = False,
        structured_analysis: Annotated[
            bool,
            Field(
                description=(
                    "When true, return structured `observations` and `anomalies` per image instead of "
                    "a plain answer, as a check for AI-generation defects. Three checks raise anomalies: "
                    "a learned defect probe that scores every detected hand and face crop with DINOv2 "
                    "('Flagged for a look: ...', the main signal: it can see a fused or misshapen "
                    "hand), generator signatures in metadata, and low-confidence text as likely "
                    "generated gibberish. On 299 AI images from six generators it never trained on, the "
                    "probe alone caught 45% of images with a defect and flagged 16% of clean ones: an "
                    "anomaly is a lead to check, not a verdict, and no anomaly does not mean the image is "
                    "clean. It only looks at hands and faces, so an extra arm or a fused body is usually "
                    "missed. Every probe crop's score is listed in `observations` (source "
                    "'defect_probe'). A per-person body-part count also reports any person with too many "
                    "limbs as an observation (source 'detector'), not an anomaly: on clean images it is "
                    "usually a detection error. Loads DINOv2-large (~1.2GB) when a hand or face is found. "
                    "Each entry has `image_size`, and an observation or anomaly about one region carries "
                    "`box` ([x1, y1, x2, y2] pixels, ready for caption(region=...)) and `part`. The metadata "
                    "check reads the Software tag and the records generators write themselves "
                    "(Automatic1111/Forge and ComfyUI PNG chunks, InvokeAI metadata, an XMP digital source "
                    "type of trained algorithmic media); finding none is no evidence either way."
                )
            ),
        ] = False,
        presence_check: Annotated[
            bool,
            Field(
                description=(
                    "When true (default), a What/Which/Who/Where question that does not get the OCR "
                    "context is preceded by a short check asking whether the thing it asks about is in "
                    "the image; if the check says no, the question is asked with an instruction to answer "
                    "that there is none. On 780 fresh questions: 81.2% right vs 76.0% without it, and "
                    "questions about an absent object 49% -> 98% right, but it denied a real object on 3 "
                    "of 184 other changed questions (1.7 points; its pre-set limit was 1.0). Adds ~4 s to "
                    "those questions. Set false for speed, or when a question names a real object with a "
                    "detail that may be wrong (it can then answer that the object is not there)."
                )
            ),
        ] = True,
        verify_presence: Annotated[
            bool,
            Field(
                description=(
                    "When true, an 'Is/Are there X?' question answered yes is checked: detect_objects runs at its "
                    "defaults and, if it boxes nothing, count_objects; if neither finds X the answer becomes 'No.' "
                    "with the model's own answer kept in `presence`. On 518 fresh photo questions (262 about absent "
                    "things, 256 about present ones, round 39): wrong yes on absent things 17.6% -> 6.9% (drop CI 7.3 "
                    "to 14.5 points), present things still found 99.6% (100% before), scenes and materials such as "
                    "snow or smoke 100%. Adds a median 11 s to a yes answer, nothing to a no or another kind of "
                    "question. Round 39's absent things were easier than an earlier set's (41.9% wrong yes there), "
                    "so expect the drop, not a fixed rate. A check that errors keeps the yes and says so. Default "
                    "false. Not combined with structured_analysis."
                )
            ),
        ] = False,
        include_context: Annotated[
            bool,
            Field(
                description=(
                    "When true, each result gets `context_used`: what the answering model was given besides the "
                    "image and question, so an answer can be traced to it. `route` is 'ocr_text' (the question got "
                    "the `ocr` reading: `ocr.text` is the exact text quoted in the prompt, '' when the prompt said "
                    "no readable text was found; `ocr.words`; `ocr.excerpted` when a long page was cut to 160 words "
                    "plus windows around the question's key words), 'presence_check' (`presence_check.reply`, and "
                    "`said_absent` when it told the model to answer that there is none) or 'question_only'; `model` "
                    "says which model answered. Describes the main answer, not check_consistency's control "
                    "question. Changes no answer. Default false."
                )
            ),
        ] = False,
        confidence: Annotated[
            bool,
            Field(
                description=(
                    "When true (default), each LFM2.5-VL answer gets `answer_confidence` {probability, status, basis}: "
                    "the calibrated chance the answer is right, from the answer's own token probabilities, the "
                    "question's kind and the prompt's route, fitted on 1,834 graded answers (those given 0.9 or more "
                    'were right about 95% of the time, 0.8 to 0.9 about 85%). `status` is "confident" at 0.933 or '
                    'more: on 916 unseen questions 21% were, right 95.4% (Wilson 91.4 to 97.5); the rest "uncertain", '
                    "right 79.4%. Counts score low (use count_objects). Not given for "
                    "Moondream2 answers, with structured_analysis, or for an answer verify_presence overturned (the "
                    "model's is kept in `presence`); not measured with check_consistency or verify_presence. No "
                    "measurable extra time. Set false to leave it out."
                )
            ),
        ] = True,
        pages: Pages = None,
    ) -> list[Any]:
        """Ask a free-form question about an image (visual question answering).

        The answer is a small model's opinion, not a measurement. On 916 fresh questions: yes/no 92%, colour 82%,
        false-premise questions 82%, object names 81%, counts 77%, reading text 74%; an answer that says there is
        none was right 93% of the time. Don't use it to check whether something is there: asked "is there a X?"
        about objects that weren't, it said yes 42% of the time; `verify_presence=true` checks such a yes with detect_objects
        and count_objects (on fresh photos, wrong yes 17.6% -> 6.9%, present things still found 99.6%). The yes/no figure holds for questions that are
        naturally yes/no, not for open questions rephrased: asking "is the answer X?" for the right and a wrong
        candidate was right on both 84.7% of the time against 81.0% for the open question (248 colour and object
        questions), and it said yes to the wrong candidate 12.5% of the time. With `structured_analysis=true`, a defect flag
        means "look here": it caught 45% of defective images and left 84% of clean ones alone, so no flag is
        not "no defects".

        Returns one dict per image: `answer`; `kind` (yes_no, colour, text or other: a fixed classifier over the
        question's wording, where count, position and object questions report "other" because the classifier
        was under 90% precise on them); `kind_reliability` `{pct, n, basis}`, how often answers to questions of
        that kind were right on round 32 (yes_no 94.4%, colour 81.9%, text 75.1%, other 81.0%); and, when the
        question is not yes/no and the answer says there is none, a `note` quoting its 93.0% rate. These are
        rates over a set of questions, not a confidence in this answer; `answer_confidence.probability` (default on)
        is the per-answer one, a calibrated chance of being right (answers given 0.9 or more were right about 95% of
        the time on the 1,834 it was fitted on), with `status` "confident" at 0.933 or more (on 916 unseen
        questions 21% were, and right 95.4%) or "uncertain" (right 79.4%). When Moondream2 answered instead (`--vqa-model
        moondream`, or LFM2.5-VL could not load), the answer carries `model: "Moondream2"` (and `fallback: true`
        when LFM failed) and a `note` in place of `kind_reliability`: those figures were measured on LFM2.5-VL.

        Answers come back as free text, often a sentence rather than a single
        word, and the model paraphrases. To read text in the image -- signage,
        logos, watermarks, stylized or cursive lettering included -- use `ocr`,
        which transcribes verbatim and returns an empty result when there is
        no text, rather than asking this tool what the text says.

        Answered by LFM2.5-VL-3B (Liquid AI) on ONNX Runtime, the model behind `caption`'s default,
        in a median of about 5 s (`--vqa-model moondream` uses Moondream2 instead). The figures above are
        79.3% overall, on a fresh set of photos, art, screenshots, documents, charts, game UI and AI images.
        A question that mentions text (written, says, label, ...), or
        a What/Which/Who/Where question asking for a name, number, price, date, sign, logo, menu item
        and so on (not a colour), gets the `ocr` engine's reading of the image as context, told to keep
        its exact spelling and to say "none" when the text or item is not there (a lone character or
        short CJK noise counts as no text; a long page keeps its first 160 words plus windows around
        the question's key words). Other What/Which/Who/Where questions first get a presence check
        (`presence_check`, default on), which makes false-premise questions far more often right, though it
        occasionally says a real object is not there. An answer is not a measurement:
        for "how many" use `count_objects`, for touching/inside `spatial_relations`.

        Set `check_consistency=true` for a reliability flag: the tool also
        asks a rephrased control question and adds, per image,
        `control_answer`, `consistent` and `confidence` to that dict. `confidence` is `"low"`
        when the two answers disagree, judged by the question's kind (see the
        parameter). Small VLMs answer open-ended judgment questions ("describe
        anything wrong in this image") with a flat default -- Moondream2 said "None" on images that all had real visible
        defects -- so "none" given twice to such a question is `"low"` too. A `low`
        result means you should not trust the answer without independent
        confirmation; a `"normal"` one is not a confirmation. When the answer is
        low-confidence, the tool also tries to route to the measurement that
        actually answers the question: it classifies the question's wording and,
        if a measurable category applies and the object names parse from the
        wording, runs that tool's measurement (`spatial_relations` for a
        contact/containment question, `count_objects` for "how many", `ocr` for a
        text-reading question, `detect_objects` for "which is largest/smallest")
        and attaches it as `cross_check`. The "largest/smallest" case detects every
        instance of the named object (as `detect_objects` does, SAM 3 on photos)
        and picks the extremum by bounding-box area, returning its box -- so
        "which circle is biggest" resolves to coordinates, not a repeated guess.
        The `count_objects` route uses `count_objects`' detection and LFM2.5-VL
        check at its defaults but not its LFM3 recount or crop check (neither was
        measured here), so its count can differ from that tool's; call
        `count_objects` for the shipped count. The cross-check is omitted when no measurement
        applies or the names can't be parsed -- it never guesses.
        """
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
            confs: list[dict[str, Any] | None] = [None] * len(answers)
            if signals:
                confs = [
                    _answer_confidence(question, sig["prompt"], a, sig["probs"])
                    for sig, a in zip(signals, answers, strict=True)
                ]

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
                            Anomaly(description="Generative metadata signature detected.", observations=[obs])
                        )

                    # Spec 20: Auto-check for generative text hallucinations
                    try:
                        easyocr = app.ocr_specialist
                        crop_results = easyocr.readtext(image)
                        for r in crop_results:
                            if r["confidence"] < 0.20:
                                obs = Observation(
                                    claim=f"Text span resembles valid language: '{r['text']}'",
                                    source="EasyOCR",
                                    corroborated=False,
                                    evidence=[
                                        f"Confidence score {r['confidence']:.2f} is abnormally low indicating structural hallucination.",
                                        f"Box: {r['box']}",
                                    ],
                                    box=[round(float(v)) for v in r["box"]],
                                    part="text",
                                )
                                anom = Anomaly(
                                    description=f"Generative text hallucination detected (gibberish/malformed): '{r['text']}'",
                                    observations=[obs],
                                    box=obs.box,
                                    part="text",
                                )
                                anomalies.append(anom)
                    except Exception as e:  # noqa: BLE001 - third-party OCR; logged, never fatal
                        logger.warning(f"Failed to run EasyOCR text hallucination check: {e}")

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

    @mcp.tool()
    def classify_image(
        ctx: Context[AppContext],
        src: ImagePath,
        labels: Annotated[
            list[str],
            Field(
                description=(
                    "The candidate answers to choose between, as short names: species ('red fox', 'coyote'), "
                    "landmarks, art styles, kinds of image, product types. 2 to 200; each is put in "
                    "'a photo of {label}'. The pick is always one of them, so include a catch-all such as "
                    "'something else' if none may fit."
                )
            ),
        ],
        pages: Pages = None,
    ) -> list[dict[str, Any]]:
        """Pick which of your labels an image shows, with a probability for each (CLIP zero-shot).

        At probability 0.5 or more it was right 197 of 198 times, and 80% on everyday photos overall. It always
        returns one of your labels, so add a catch-all like "something else" when none may fit.

        Use it whenever you can list the possible answers: which species, which landmark, which art
        style, photo or screenshot or chart. On 200 fresh species, landmark and art-style images it
        picked the right label 98.5% of the time against `query_image`'s 77.5% asked the same
        multiple-choice question, at 0.25 s per image against 10 s (VisionBench gate Z2,
        2026-10-16); on everyday COCO objects and image kinds the margin was smaller, 79.9% vs 74.1%
        (gate Z). Those images were well-known Commons files that CLIP may have seen in training, so
        expect lower on your own photos. Its probability is usable: right 197 of 198 times at 0.5 or
        more in gate Z2, and 190 of 230 against 29 of 44 below 0.5 in gate Z.

        It cannot answer an open question ("what is this?"): it only ranks the labels it is given,
        and always returns one of them, even when none is in the image. Use `caption` or
        `query_image` for that. Art styles were its weakest set (95%).

        Returns one dict per page/image: `label` (the top pick), its `probability`, and `ranking`,
        every label with its probability, highest first (they sum to 1).
        """
        app = ctx.request_context.lifespan_context
        names = clean_labels(labels)
        with get_images(src, pages) as images:
            return classify_pages(app, images, names)

    @mcp.tool()
    def batch_analyze_images(
        ctx: Context[AppContext],
        srcs: Annotated[
            list[os.PathLike[str] | str], Field(description="File paths or URLs of the images to process.")
        ],
        operation: Operation,
        question: Annotated[str, Field(description="Required when operation is 'query'.")] = "",
        object_name: Annotated[str, Field(description="Required when operation is 'detect' or 'count'.")] = "",
        pages: Pages = None,
    ) -> list[dict[str, Any]]:
        """Run one operation across many images in a single call.

        The batch form of `caption`, `ocr`, `detect_objects`, `count_objects`,
        `dense_region_caption` and `query_image` -- pick which with `operation`. Use
        it when the same question applies to a whole set of images, since it costs
        one round trip instead of one per image and loads each model once for the
        whole run.

        Failures are isolated per image: a missing file or an unreachable URL is
        reported as its own {"src", "success": false, "error"} entry and the rest
        of the batch still runs. Results come back in the order given.

        Each operation runs its named tool's default pipeline: 'caption' is `caption`'s
        default (with the image type and visible-text lines), 'detect' carries `trust`,
        'query' returns `query_image`'s default per-image dicts (`answer`, `kind`, `kind_reliability`, ...),
        and 'count' is `count_objects` at its defaults (LFM checks, LFM3 boxes,
        `count_agreement`, `crop_check`, `count_reliability`) without the SAM2
        silhouette check, so there are no `silhouette`, `consensus` or `estimates`
        fields and `separable` is "unknown" for a count of 1. None of the opt-in
        flags (`verify_text`, `check_consistency`, ...) are available here.

        For a single image, call the named tool directly -- its arguments are
        checked up front rather than depending on `operation`.
        """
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
                results.append({"src": str(src), "success": False, "error": str(e)})
        return results
