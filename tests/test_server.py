import json
import os
import socketserver
import threading
from collections.abc import AsyncGenerator, Generator
from functools import partial
from http import server
from pathlib import Path
from typing import cast

import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.types import TextContent
from PIL import Image

TEST_DIR = Path(__file__).resolve().parent
SAMPLE_IMAGE_FILEPATH = str(TEST_DIR / "sample.jpg")
DEFECT_TEST6_FILEPATH = str(TEST_DIR / "defect_test6.jpg")
SAMPLE_PDF_FILEPATH = str(TEST_DIR / "sample.pdf")
SPATIAL_TOUCH_SEPARATE_FILEPATH = str(TEST_DIR / "spatial_touch_separate.png")
SPATIAL_CONTAINMENT_FILEPATH = str(TEST_DIR / "spatial_containment.png")
LAYOUT_TWO_COLUMN_FILEPATH = str(TEST_DIR / "layout_two_column.png")
TABLE_RULED_GRID_FILEPATH = str(TEST_DIR / "table_ruled_grid.png")
DETECT_BLANK_CANVAS_FILEPATH = str(TEST_DIR / "detect_blank_canvas.png")
SIZE_THREE_CIRCLES_FILEPATH = str(TEST_DIR / "size_three_circles.png")
COUNT_CLUTTERED_TARGET_FILEPATH = str(TEST_DIR / "count_cluttered_target.png")

# CI sets FVM_TEST_MEMORY_BUDGET (GB): on the 16 GB runner the persistent test server held every model and the OS
# paged ~12 GB out with swap full (2026-12-21), so there the MemoryManager releases idle models first instead.
# Read here rather than passed as an env var, since the stdio client hands the server only whitelisted variables.
_BUDGET = os.environ.get("FVM_TEST_MEMORY_BUDGET")
SERVER_PARAMS = StdioServerParameters(
    command="uv",
    args=[
        "run",
        "fusion-vision-mcp",
        "--memory-mode",
        "persistent",
        "--model",
        "florence-community/Florence-2-base",
        *(["--memory-budget", _BUDGET] if _BUDGET else []),
    ],
)


@pytest.fixture(scope="module")
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="module")
async def mcp_client_session() -> AsyncGenerator[ClientSession, None]:
    async with stdio_client(SERVER_PARAMS) as streams, ClientSession(streams[0], streams[1]) as session:
        await session.initialize()
        yield session


@pytest.fixture(scope="module")
def static_file_server() -> Generator[str, None, None]:
    with socketserver.TCPServer(
        ("", 0),
        partial(server.SimpleHTTPRequestHandler, directory=os.path.dirname(__file__)),
    ) as httpd:
        port = httpd.server_address[1]
        server_thread = threading.Thread(target=httpd.serve_forever)
        server_thread.start()

        try:
            yield f"http://localhost:{port}"
        finally:
            httpd.shutdown()
            httpd.server_close()
            server_thread.join()


@pytest.mark.anyio
async def test_list_tools(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.list_tools()
    tools = {tool.name for tool in res.tools}

    assert tools == {
        "caption",
        "ocr",
        "detect_objects",
        "count_objects",
        "dense_region_caption",
        "query_image",
        "classify_image",
        "batch_analyze_images",
        "process",
        "spatial_relations",
        "segment",
        "estimate_depth",
        "score_aesthetics",
        "measure_framing",
        "server_status",
    }


@pytest.mark.anyio
async def test_server_status_reports_managed_memory(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool("server_status", arguments={})
    status = json.loads(cast(TextContent, res.content[0]).text)

    assert status["managed"] is True
    assert {"LFM2.5-VL ONNX", "SAM 3", "Florence-2"} <= {m["model"] for m in status["models"]}
    assert status["machine"]["ram_free_gb"] > 0


@pytest.mark.anyio
async def test_caption(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "caption",
        arguments={"src": SAMPLE_IMAGE_FILEPATH},
    )
    text = "\n".join(cast(TextContent, c).text for c in res.content)

    assert len(text) > 0
    assert not res.is_error


@pytest.mark.anyio
async def test_caption_deep_uses_the_long_captioner(mcp_client_session: ClientSession) -> None:
    default = await mcp_client_session.call_tool("caption", arguments={"src": SAMPLE_IMAGE_FILEPATH})
    deep = await mcp_client_session.call_tool("caption", arguments={"src": SAMPLE_IMAGE_FILEPATH, "deep": True})
    default_text = "\n".join(cast(TextContent, c).text for c in default.content)
    deep_text = "\n".join(cast(TextContent, c).text for c in deep.content)

    assert not deep.is_error
    assert len(deep_text) > 0
    assert deep_text != default_text
    # Wave 1 CAP-4 (2026-12-04): the LFM `deep` caption starts with the CLIP type line too.
    assert deep_text.startswith("Image type: ")


@pytest.mark.anyio
async def test_caption_url(mcp_client_session: ClientSession, static_file_server: str) -> None:
    res = await mcp_client_session.call_tool(
        "caption",
        arguments={"src": static_file_server + "/layout_two_column.png"},
    )
    text = "\n".join(cast(TextContent, c).text for c in res.content)

    assert len(text) > 0
    assert not res.is_error


@pytest.mark.anyio
async def test_caption_pdf(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "caption",
        arguments={"src": SAMPLE_PDF_FILEPATH},
    )
    text = "\n".join(cast(TextContent, c).text for c in res.content)

    assert len(text) > 0
    assert not res.is_error


@pytest.mark.anyio
async def test_caption_pdf_from_web(mcp_client_session: ClientSession, static_file_server: str) -> None:
    res = await mcp_client_session.call_tool(
        "caption",
        arguments={"src": static_file_server + "/sample.pdf"},
    )
    text = "\n".join(cast(TextContent, c).text for c in res.content)

    assert len(text) > 0
    assert not res.is_error


@pytest.mark.anyio
async def test_caption_verify_text_returns_caption_and_text_regions(mcp_client_session: ClientSession) -> None:
    """`verify_text=true` returns the caption plus verbatim OCR spans to cross-check it."""
    res = await mcp_client_session.call_tool(
        "caption",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "verify_text": True},
    )
    pages = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert len(pages) == 1
    page = pages[0]
    assert "caption" in page and "text_regions" in page
    assert page["caption"]
    # Each text region is a {text, box} with a 4-int box.
    for region in page["text_regions"]:
        assert "text" in region and "box" in region
        assert len(region["box"]) == 4
    # The spans are the `ocr` engine's first reading, which finds no text on the sample flower (Wave 1 CAP-1, V2;
    # Florence-2's <OCR_WITH_REGION> returned one span here).
    assert page["text_regions"] == []


@pytest.mark.anyio
async def test_ocr(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "ocr",
        arguments={"src": LAYOUT_TWO_COLUMN_FILEPATH},
    )
    text = "\n".join(cast(TextContent, c).text for c in res.content)

    assert not res.is_error
    assert len(text) > 0
    assert "Alice" in text


@pytest.mark.anyio
async def test_ocr_textless_image_returns_no_text(mcp_client_session: ClientSession) -> None:
    """An image with no text must come back empty rather than inventing something.

    `sample.jpg` is a paper flower carrying no text at all. Florence-2's OCR head used
    to emit *something* here, which is why this assertion used to read `len(text) > 0`;
    EasyOCR correctly returns nothing. Asserting non-empty text on a text-free image is
    asserting a hallucination, so the expectation is inverted.
    """
    res = await mcp_client_session.call_tool(
        "ocr",
        arguments={"src": SAMPLE_IMAGE_FILEPATH},
    )
    text = "".join(cast(TextContent, c).text for c in res.content).strip()

    assert not res.is_error
    assert text == ""


@pytest.mark.anyio
async def test_ocr_tables_returns_the_agreed_grid(mcp_client_session: ClientSession) -> None:
    """`ocr(tables=true)` on tables round 44's s12_grid_basic: both readers agree on 11 x 4, and cells read verbatim."""
    res = await mcp_client_session.call_tool("ocr", arguments={"src": TABLE_RULED_GRID_FILEPATH, "tables": True})
    assert not res.is_error
    page = json.loads(cast(TextContent, res.content[0]).text)
    [table] = page["tables"]
    assert (table["rows"], table["cols"]) == (11, 4)
    assert table["cells"][0] == ["Category", "Planned", "Actual", "Variance"]
    assert table["cells"][1][:2] == ["Training", "$1,839"]
    assert page["tables_note"].startswith("Tables are returned only where")


@pytest.mark.anyio
async def test_ocr_tables_on_a_textless_photo_returns_none(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool("ocr", arguments={"src": SAMPLE_IMAGE_FILEPATH, "tables": True})
    assert not res.is_error
    page = json.loads(cast(TextContent, res.content[0]).text)
    assert page["tables"] == [] and page["text"] == ""


@pytest.mark.anyio
async def test_ocr_aggressive_tables_reads_the_grid_and_not_the_photo(mcp_client_session: ClientSession) -> None:
    """`ocr(tables="aggressive")`: Heron finds the grid and Table Transformer reads it 11 x 4; the flower has none."""
    res = await mcp_client_session.call_tool(
        "ocr", arguments={"src": TABLE_RULED_GRID_FILEPATH, "tables": "aggressive"}
    )
    assert not res.is_error
    page = json.loads(cast(TextContent, res.content[0]).text)
    [table] = page["tables"]
    assert (table["rows"], table["cols"]) == (11, 4)
    assert table["cells"][0] == ["Category", "Planned", "Actual", "Variance"]
    assert page["tables_note"].startswith("Aggressive mode")
    res = await mcp_client_session.call_tool("ocr", arguments={"src": SAMPLE_IMAGE_FILEPATH, "tables": "aggressive"})
    assert not res.is_error
    page = json.loads(cast(TextContent, res.content[0]).text)
    assert page["tables"] == [] and page["text"] == ""


@pytest.mark.anyio
async def test_ocr_url(mcp_client_session: ClientSession, static_file_server: str) -> None:
    res = await mcp_client_session.call_tool(
        "ocr",
        arguments={"src": static_file_server + "/layout_two_column.png"},
    )
    text = "\n".join(cast(TextContent, c).text for c in res.content)

    assert len(text) > 0
    assert not res.is_error


@pytest.mark.anyio
async def test_ocr_pdf(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "ocr",
        arguments={"src": SAMPLE_PDF_FILEPATH},
    )

    # sample.pdf renders the same text-free image as sample.jpg, so this pins the PDF
    # decode path (one page in, one result out) rather than the transcription itself.
    assert not res.is_error
    assert len(res.content) == 1


@pytest.mark.anyio
async def test_ocr_pdf_from_web(mcp_client_session: ClientSession, static_file_server: str) -> None:
    res = await mcp_client_session.call_tool(
        "ocr",
        arguments={"src": static_file_server + "/sample.pdf"},
    )

    # Same rationale as test_ocr_pdf: this covers fetch + decode, not transcription.
    assert not res.is_error
    assert len(res.content) == 1


@pytest.mark.anyio
async def test_ocr_with_regions_returns_text_and_boxes(mcp_client_session: ClientSession) -> None:
    """`detail=true` returns each text span alongside its page-coordinate box."""
    res = await mcp_client_session.call_tool(
        "ocr",
        arguments={"src": LAYOUT_TWO_COLUMN_FILEPATH, "detail": True},
    )
    pages = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert len(pages) == 1
    page = pages[0]
    assert "text" in page and "text_regions" in page
    assert len(page["text_regions"]) > 0
    # Every region carries a non-empty text and a 4-int box in page coordinates, except LFM2.5-VL's
    # appended lines (`lfm_read`), which have none.
    for region in page["text_regions"]:
        assert region["text"]
        if region.get("source") == "lfm":
            assert region["box"] is None and region["confidence"] is None
            continue
        assert len(region["box"]) == 4
        assert all(isinstance(v, int) for v in region["box"])
    # The joined text is the concatenation of the per-region texts.
    assert page["text"] == "\n".join(r["text"] for r in page["text_regions"])


@pytest.mark.anyio
async def test_ocr_with_regions_false_keeps_string_shape(mcp_client_session: ClientSession) -> None:
    """`detail=false` (default) keeps the original list[str] return shape."""
    res = await mcp_client_session.call_tool(
        "ocr",
        arguments={"src": LAYOUT_TWO_COLUMN_FILEPATH},
    )
    text = "\n".join(cast(TextContent, c).text for c in res.content)

    assert not res.is_error
    assert len(text) > 0


@pytest.mark.anyio
async def test_detect_objects(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "detect_objects",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "object_name": "person"},
    )
    regions = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "bboxes" in regions
    assert "labels" in regions


@pytest.mark.anyio
async def test_detect_objects_returns_center_points_alongside_boxes(mcp_client_session: ClientSession) -> None:
    """Center points used to be their own tool; they now ride along with the boxes."""
    res = await mcp_client_session.call_tool(
        "detect_objects",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "object_name": "person"},
    )
    regions = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "points" in regions
    # Points are centres, so each one carries an x and a y, one per box.
    assert len(regions["points"]) == len(regions["bboxes"])
    assert all(len(point) == 2 for point in regions["points"])
    for (x1, y1, x2, y2), (px, py) in zip(regions["bboxes"], regions["points"], strict=True):
        assert px == pytest.approx((x1 + x2) / 2)
        assert py == pytest.approx((y1 + y2) / 2)


@pytest.mark.anyio
async def test_detect_objects_generic_noun_on_blank_canvas_finds_nothing(mcp_client_session: ClientSession) -> None:
    """The measured false positive: a vague noun on a blank canvas used to return a
    near-full-frame box rather than nothing. Only the exact generic vocabulary
    (query_policy.is_generic_query) triggers the guard -- see the specific-noun test below
    for confirmation that this doesn't over-apply."""
    res = await mcp_client_session.call_tool(
        "detect_objects",
        arguments={"src": DETECT_BLANK_CANVAS_FILEPATH, "object_name": "object"},
    )
    regions = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert regions["bboxes"] == []


@pytest.mark.anyio
async def test_detect_objects_specific_noun_on_blank_canvas_is_unfiltered(
    mcp_client_session: ClientSession,
) -> None:
    """The generic-query guard must not suppress a specific noun's result, even a
    wrong/spurious one on a blank canvas -- only the exact vague vocabulary is filtered."""
    res = await mcp_client_session.call_tool(
        "detect_objects",
        arguments={"src": DETECT_BLANK_CANVAS_FILEPATH, "object_name": "the small object on the left"},
    )
    regions = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "bboxes" in regions


@pytest.mark.anyio
async def test_count_objects(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "object_name": "petal"},
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert isinstance(counted["count"], int)
    # The count IS the number of detections kept -- that equality is the whole point of
    # the tool, since `detect_objects`' region count is explicitly not a tally.
    assert counted["count"] == len(counted["bboxes"])
    assert len(counted["labels"]) == len(counted["bboxes"])
    if counted["count_basis"] == "lfm3_boxes":
        # C1: LFM3-VL's boxes made the count, so it carries no per-box scores; the detector's are kept beside it.
        assert counted["scores"] is None
        scores = counted["detector_boxes"]["scores"]
        assert len(scores) == len(counted["detector_boxes"]["bboxes"])
    else:
        scores = counted["scores"]
        assert len(scores) == len(counted["bboxes"])
    assert all(0.0 <= score <= 1.0 for score in scores)
    assert isinstance(counted["group_boxes_dropped"], int)


@pytest.mark.anyio
async def test_count_objects_adaptive_threshold_suppresses_distractors(mcp_client_session: ClientSession) -> None:
    """Sprint 3's headline case: a target star among 18 muted-color distractor shapes.

    At the fixed 0.15 threshold this returns 6 (the true star plus 5 false positives,
    scores 0.19-0.32, all comfortably below the target's 0.90). Missing before this
    sprint -- nothing in the shipped test suite exercised adaptive thresholding end to
    end, despite it now being the tool's default.
    """
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={
            "src": COUNT_CLUTTERED_TARGET_FILEPATH,
            "object_name": "yellow star",
            "verify_silhouette": False,
        },
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert counted["count"] == 1
    assert counted["adaptive_threshold"]["used"] is True


@pytest.mark.anyio
async def test_count_objects_adaptive_threshold_false_preserves_old_behaviour(
    mcp_client_session: ClientSession,
) -> None:
    """`adaptive_threshold=false` must reproduce the pre-Sprint-3 fixed-threshold count
    on the exact same fixture the adaptive case above fixes -- the escape hatch has to
    actually work, not just exist."""
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={
            "src": COUNT_CLUTTERED_TARGET_FILEPATH,
            "object_name": "yellow star",
            "verify_silhouette": False,
            "adaptive_threshold": False,
            # The pre-Sprint-3 fixed threshold; the default is 0.425 now, which already
            # drops these distractors (0.19-0.32) without the adaptive step.
            "threshold": 0.15,
        },
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert counted["count"] > 1
    assert "adaptive_threshold" not in counted


@pytest.mark.anyio
async def test_count_objects_returns_pixel_space_boxes(mcp_client_session: ClientSession) -> None:
    """Boxes must land on the image's own pixel grid, matching detect_objects."""
    with Image.open(SAMPLE_IMAGE_FILEPATH) as img:
        width, height = img.size

    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "object_name": "petal"},
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    # A box still in normalized space would sit inside 0-1 and fail this on any real image.
    for x1, y1, x2, y2 in counted["bboxes"]:
        assert 0 <= x1 <= width and 0 <= x2 <= width
        assert 0 <= y1 <= height and 0 <= y2 <= height
    for (x1, y1, x2, y2), (px, py) in zip(counted["bboxes"], counted["points"], strict=True):
        assert px == pytest.approx((x1 + x2) / 2)
        assert py == pytest.approx((y1 + y2) / 2)


@pytest.mark.anyio
async def test_count_objects_adds_a_silhouette_when_it_finds_only_one(mcp_client_session: ClientSession) -> None:
    """A lone detection is the collapse case, so it gets a geometric second opinion."""
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "object_name": "petal"},
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    if counted["count"] == 1:
        # `count` is never rewritten -- the estimate arrives beside it, not instead.
        assert counted["count"] == 1
        assert "lobes" in counted["silhouette"]
        assert counted["silhouette"]["box"] == [int(v) for v in counted["bboxes"][0]]
    else:
        assert "silhouette" not in counted


@pytest.mark.anyio
async def test_count_objects_can_skip_the_silhouette_check(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "object_name": "petal", "verify_silhouette": False},
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "silhouette" not in counted


@pytest.mark.anyio
async def test_count_objects_adds_consensus_and_separability(mcp_client_session: ClientSession) -> None:
    """`consensus=true` (opt-in since 2026-10-27) adds a second-opinion count; `separable` is always there.

    sample.jpg + "petal" is the canonical collapse case: count=1, by_distance=1,
    by_radial=8, agreement=False.  The tool's own docstring names this as the
    overlapping-petal example nothing local can count honestly, so separable
    must be "no" here, not "yes".
    """
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "object_name": "petal", "consensus": True},
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "consensus" in counted
    assert "separable" in counted
    assert "semantic_ambiguity" in counted
    assert "count_semantics" in counted
    assert counted["consensus"]["detector_count"] == counted["count"]
    assert isinstance(counted["consensus"]["region_label_count"], int)
    assert isinstance(counted["consensus"]["agree"], bool)

    if counted["count"] == 1 and counted.get("silhouette") and counted["silhouette"].get("by_radial", 0) > 1:
        # This is the canonical rosette collapse: distance says 1, radial says N,
        # separable must reflect the ambiguity, not assert a clean count.
        assert counted["separable"] == "no", (
            f"Expected separable='no' on the rosette collapse case "
            f"(count=1, by_radial={counted['silhouette'].get('by_radial')}), "
            f"got '{counted['separable']}'"
        )
        assert counted["semantic_ambiguity"] is True
        assert counted["count_semantics"] == "minimum_visible_instances"
        assert "ambiguity" in counted
        assert counted["ambiguity"]["ambiguous"] is True
        assert counted["ambiguity"]["reason"] is not None
        assert isinstance(counted["ambiguity"]["evidence"], list)
    assert counted["separable"] in ("yes", "no", "unknown")


@pytest.mark.anyio
async def test_count_objects_can_skip_consensus(mcp_client_session: ClientSession) -> None:
    """The default (`consensus=false`) omits the dense-region tally but still reports `separable`."""
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "object_name": "petal", "verify_silhouette": False},
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "consensus" not in counted
    assert "nested_boxes_dropped" in counted
    # No silhouette was measured, so a single region cannot be confirmed either way.
    assert counted["separable"] in ("yes", "unknown")


@pytest.mark.anyio
async def test_count_objects_generic_noun_on_blank_canvas_finds_nothing(mcp_client_session: ClientSession) -> None:
    """Sprint 1: the same generic-query/full-frame guard shipped for detect_objects,
    extended to count_objects's plain (non-clip_art) Grounding DINO path. Measured
    live against the *unmodified* guard-less path: GroundingDino.detect_objects("object")
    on this fixture returns one box spanning nearly the whole frame (score 0.46),
    which would otherwise be counted as a real instance instead of nothing found.
    """
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={"src": DETECT_BLANK_CANVAS_FILEPATH, "object_name": "object", "verify_silhouette": False},
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert counted["bboxes"] == []
    assert counted["count"] == 0


@pytest.mark.anyio
async def test_count_objects_specific_noun_on_blank_canvas_is_unfiltered(
    mcp_client_session: ClientSession,
) -> None:
    """The guard must not over-apply here either -- only the exact generic vocabulary
    is filtered, mirroring detect_objects's own specific-noun regression test."""
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={
            "src": DETECT_BLANK_CANVAS_FILEPATH,
            "object_name": "the small object on the left",
            "verify_silhouette": False,
        },
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "bboxes" in counted
    assert "generic_full_frame_dropped" not in counted


@pytest.mark.anyio
async def test_batch_analyze_images_requires_object_name_for_count(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "batch_analyze_images",
        arguments={"srcs": [SAMPLE_IMAGE_FILEPATH], "operation": "count"},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert not results[0]["success"]
    assert "object_name" in results[0]["error"]


@pytest.mark.anyio
async def test_dense_region_caption(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "dense_region_caption",
        arguments={"src": SAMPLE_IMAGE_FILEPATH},
    )
    regions = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "bboxes" in regions
    assert "labels" in regions


@pytest.mark.anyio
async def test_batch_analyze_images_rejects_unknown_operation(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "batch_analyze_images",
        arguments={"srcs": [SAMPLE_IMAGE_FILEPATH], "operation": "translate"},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    # Per-image isolation means a bad operation surfaces as a failed entry, not a raised call.
    assert not res.is_error
    assert not results[0]["success"]


@pytest.mark.anyio
async def test_batch_analyze_images_requires_object_name_for_detect(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "batch_analyze_images",
        arguments={"srcs": [SAMPLE_IMAGE_FILEPATH], "operation": "detect"},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert not results[0]["success"]
    assert "object_name" in results[0]["error"]


@pytest.mark.anyio
async def test_batch_analyze_images(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "batch_analyze_images",
        arguments={"srcs": [SAMPLE_IMAGE_FILEPATH, SAMPLE_IMAGE_FILEPATH], "operation": "ocr"},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert len(results) == 2
    assert all(item["success"] for item in results)


@pytest.mark.anyio
async def test_batch_analyze_images_reports_failures_per_image(mcp_client_session: ClientSession) -> None:
    missing = str(TEST_DIR / "does-not-exist.jpg")
    res = await mcp_client_session.call_tool(
        "batch_analyze_images",
        arguments={"srcs": [SAMPLE_IMAGE_FILEPATH, missing], "operation": "ocr"},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    # A bad image must not abort the batch: the good one still reports a result.
    assert not res.is_error
    assert results[0]["success"]
    assert not results[1]["success"]
    assert results[1]["error"]


@pytest.mark.anyio
async def test_process(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "process",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "prompt": "<CAPTION>"},
    )
    text = "\n".join(cast(TextContent, c).text for c in res.content)

    assert len(text) > 0
    assert not res.is_error


@pytest.mark.anyio
async def test_process_url(mcp_client_session: ClientSession, static_file_server: str) -> None:
    res = await mcp_client_session.call_tool(
        "process",
        arguments={"src": static_file_server + "/sample.jpg", "prompt": "<CAPTION>"},
    )
    text = "\n".join(cast(TextContent, c).text for c in res.content)

    assert len(text) > 0
    assert not res.is_error


@pytest.mark.anyio
async def test_process_pdf(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "process",
        arguments={"src": SAMPLE_PDF_FILEPATH, "prompt": "<CAPTION>"},
    )
    text = "\n".join(cast(TextContent, c).text for c in res.content)

    assert len(text) > 0
    assert not res.is_error


@pytest.mark.anyio
async def test_process_pdf_from_web(mcp_client_session: ClientSession, static_file_server: str) -> None:
    res = await mcp_client_session.call_tool(
        "process",
        arguments={"src": static_file_server + "/sample.pdf", "prompt": "<CAPTION>"},
    )
    text = "\n".join(cast(TextContent, c).text for c in res.content)

    assert len(text) > 0
    assert not res.is_error


@pytest.mark.anyio
@pytest.mark.parametrize("prompt", ["<OD>", "<REGION_PROPOSAL>", "<OCR_WITH_REGION>"])
async def test_process_handles_structured_task_tokens(mcp_client_session: ClientSession, prompt: str) -> None:
    """These three are the exact examples process's own docstring names as valid uses, but a
    structured task token decodes to a dict rather than a string, and calling `.strip()` on
    that crashed here until `Florence2.generate` learned to JSON-encode a non-string result.
    """
    res = await mcp_client_session.call_tool(
        "process",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "prompt": prompt},
    )
    text = "\n".join(cast(TextContent, c).text for c in res.content)

    assert not res.is_error
    parsed = json.loads(text)
    assert isinstance(parsed, dict)


@pytest.mark.anyio
async def test_score_aesthetics(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "score_aesthetics",
        arguments={"src": SAMPLE_IMAGE_FILEPATH},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert len(results) == 1
    assert "score" in results[0]
    assert "rating" in results[0]


@pytest.mark.anyio
async def test_classify_image(mcp_client_session: ClientSession) -> None:
    """`tests/sample.jpg` is a paper flower: CLIP must pick it over unrelated labels, probabilities summing to 1."""
    res = await mcp_client_session.call_tool(
        "classify_image",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "labels": ["paper flower", "car", "dog", " car ", "city skyline"]},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert len(results) == 1
    assert results[0]["label"] == "paper flower"
    assert results[0]["ranking"][0]["label"] == "paper flower"
    assert len(results[0]["ranking"]) == 4  # " car " is a duplicate of "car"
    assert abs(sum(r["probability"] for r in results[0]["ranking"]) - 1) < 1e-3


@pytest.mark.anyio
async def test_classify_image_needs_two_labels(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "classify_image", arguments={"src": SAMPLE_IMAGE_FILEPATH, "labels": ["flower", "  "]}
    )
    assert res.is_error


@pytest.mark.anyio
async def test_score_aesthetics_pdf(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "score_aesthetics",
        arguments={"src": SAMPLE_PDF_FILEPATH},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert len(results) >= 1
    assert all("score" in item for item in results)


@pytest.mark.anyio
async def test_score_aesthetics_with_style_context(mcp_client_session: ClientSession) -> None:
    """`style_context=true` adds the image's medium (from CLIP zero-shot) to the score."""
    res = await mcp_client_session.call_tool(
        "score_aesthetics",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "style_context": True},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert len(results) == 1
    assert "style" in results[0]
    assert "style_distribution" in results[0]
    assert len(results[0]["style_distribution"]) == 16


@pytest.mark.anyio
async def test_score_aesthetics_style_context_false_omits_style(mcp_client_session: ClientSession) -> None:
    """`style_context=false` (default) keeps the original {score, rating} shape."""
    res = await mcp_client_session.call_tool(
        "score_aesthetics",
        arguments={"src": SAMPLE_IMAGE_FILEPATH},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert "style" not in results[0]


@pytest.mark.anyio
async def test_score_aesthetics_enrichment(mcp_client_session: ClientSession) -> None:
    """Sprint 13: ensures photographic_aesthetic and photographic_aesthetic_applicable are returned."""
    res = await mcp_client_session.call_tool(
        "score_aesthetics",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "style_context": True},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert "score" in results[0]
    assert "photographic_aesthetic" in results[0]
    assert results[0]["photographic_aesthetic"] == results[0]["score"]

    assert "photographic_aesthetic_applicable" in results[0]
    assert "technical_quality" in results[0]
    # We do not assert IQA logic here because it's optional, but we check the key presence
    # Since it's handled in `_enrich_aesthetics`, if IQA isn't installed it's `None`, else float
    assert results[0]["technical_quality"] is None or isinstance(results[0]["technical_quality"], float)


@pytest.mark.anyio
async def test_query_image_check_consistency_returns_agreement_fields(
    mcp_client_session: ClientSession,
) -> None:
    """`check_consistency=true` returns answer/control/consistent/confidence per image."""
    res = await mcp_client_session.call_tool(
        "query_image",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "question": "What is in this image?", "check_consistency": True},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert len(results) == 1
    r = results[0]
    assert {"answer", "control_answer", "consistent", "confidence"} <= set(r.keys())
    assert r["confidence"] in ("low", "normal")


@pytest.mark.anyio
async def test_query_image_default_returns_answer_and_reliability(
    mcp_client_session: ClientSession,
) -> None:
    """Without `check_consistency` each image still gets a dict: the answer plus `kind` and `kind_reliability`."""
    res = await mcp_client_session.call_tool(
        "query_image",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "question": "What colour is the flower?"},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert len(results) == 1
    assert results[0]["answer"]
    assert results[0]["kind"] == "colour"
    assert results[0]["kind_reliability"] == {"pct": 81.9, "n": 171, "basis": "round 32"}


def _two_page_pdf(tmp_path: Path) -> str:
    """`sample.jpg` as both pages of a PDF, for the tools that use one page of a PDF (step 3's scope fields)."""
    pdf = tmp_path / "two_pages.pdf"
    with Image.open(SAMPLE_IMAGE_FILEPATH) as im:
        rgb = im.convert("RGB")
        rgb.save(pdf, format="PDF", save_all=True, append_images=[rgb])
    return str(pdf)


@pytest.mark.anyio
async def test_measure_framing_says_which_pdf_page_it_assessed(
    mcp_client_session: ClientSession, tmp_path: Path
) -> None:
    """On a PDF of more than one page `measure_framing` names the page it assessed; a single image gets no such key."""
    pdf = _two_page_pdf(tmp_path)
    res = await mcp_client_session.call_tool(
        "measure_framing", arguments={"src": pdf, "target_subject": "flower", "pages": [2]}
    )
    assert not res.is_error
    r = json.loads(cast(TextContent, res.content[0]).text)
    assert (r["assessed_page"], r["assessed_page_count"]) == (2, 2)

    res = await mcp_client_session.call_tool(
        "measure_framing", arguments={"src": SAMPLE_IMAGE_FILEPATH, "target_subject": "flower"}
    )
    r = json.loads(cast(TextContent, res.content[0]).text)
    assert "assessed_page" not in r


@pytest.mark.anyio
async def test_score_aesthetics_names_the_reference_page(mcp_client_session: ClientSession, tmp_path: Path) -> None:
    """`compare_with` uses the reference's first page; with a multi-page reference each entry says so."""
    pdf = _two_page_pdf(tmp_path)
    res = await mcp_client_session.call_tool(
        "score_aesthetics", arguments={"src": SAMPLE_IMAGE_FILEPATH, "compare_with": pdf}
    )
    assert not res.is_error
    entries = [json.loads(cast(TextContent, c).text) for c in res.content]
    assert [(e["reference_page"], e["reference_page_count"]) for e in entries] == [(1, 2)]


@pytest.mark.anyio
async def test_query_image_include_context_reports_the_ocr_route(
    mcp_client_session: ClientSession,
) -> None:
    """`include_context=true` on a text question over a text-free image reports the OCR route with no quoted text,
    and the default response carries no `context_used` (Output_And_Ingestion_Plan step 2)."""
    question = "What does the sign say?"
    res = await mcp_client_session.call_tool(
        "query_image", arguments={"src": SAMPLE_IMAGE_FILEPATH, "question": question, "include_context": True}
    )
    (r,) = [json.loads(cast(TextContent, c).text) for c in res.content]
    assert not res.is_error
    assert r["context_used"]["route"] == "ocr_text"
    assert r["context_used"]["ocr"] == {"text": "", "words": 0, "excerpted": False}
    assert r["context_used"]["model"] == "LFM2.5-VL-3B"

    res = await mcp_client_session.call_tool(
        "query_image", arguments={"src": SAMPLE_IMAGE_FILEPATH, "question": question}
    )
    (plain,) = [json.loads(cast(TextContent, c).text) for c in res.content]
    assert "context_used" not in plain
    assert {k: v for k, v in r.items() if k != "context_used"} == plain


@pytest.mark.anyio
async def test_query_image_verify_presence_checks_a_yes(
    mcp_client_session: ClientSession,
) -> None:
    """`verify_presence=true` on an "Is there X?" question the model answers yes adds `presence` from the real checks."""
    res = await mcp_client_session.call_tool(
        "query_image",
        arguments={
            "src": SAMPLE_IMAGE_FILEPATH,
            "question": "Is there a flower in this image?",
            "verify_presence": True,
        },
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    r = results[0]
    if r.get("presence") is None:  # the model said no: nothing to check
        assert not r["answer"].lower().startswith("yes")
        return
    p = r["presence"]
    assert p["target"] == "flower"
    assert p["detect_objects"].get("found") is not None
    assert p["verified"] is (r["answer"] == p["model_answer"])


@pytest.mark.anyio
async def test_query_image_text_question_on_textless_image_says_none(
    mcp_client_session: ClientSession,
) -> None:
    """A question about text that is not there gets LFM's "there is none", not invented text.

    This is the false-premise case LFM won the round 23 gate on (65.7% vs Moondream2's 13.3%): the question names
    text, so `ocr`'s (empty) reading of the text-free `sample.jpg` goes in front of it.
    """
    res = await mcp_client_session.call_tool(
        "query_image",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "question": "What text is written on the vase?"},
    )
    text = "\n".join(cast(TextContent, c).text for c in res.content).lower()

    assert not res.is_error
    assert "no text" in text or "none" in text


@pytest.mark.anyio
async def test_query_image_structured_analysis_returns_anomalies(
    mcp_client_session: ClientSession,
) -> None:
    """`structured_analysis=true` returns structured observation/anomaly payloads per image."""
    res = await mcp_client_session.call_tool(
        "query_image",
        arguments={"src": DEFECT_TEST6_FILEPATH, "question": "What is in this image?", "structured_analysis": True},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert len(results) == 1
    r = results[0]
    assert {"answer", "observations", "anomalies"} <= set(r.keys())
    assert isinstance(r["observations"], list)
    assert isinstance(r["anomalies"], list)
    # Step B: never a verdict; the status and the probe's two operating figures travel with the result.
    assert r["defect_status"] == (
        "flagged for a look" if r["anomalies"] else "not flagged (misses about half of defective images)"
    )
    assert r["defect_probe_figures"]["caught_pct"] == 44.8
    assert r["defect_probe_figures"]["clean_left_alone_pct"] == 84.1


@pytest.mark.anyio
async def test_measure_framing(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "measure_framing",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "target_subject": "person", "check_background": True},
    )
    result = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "aesthetics" in result
    assert "framing" in result
    assert {"horizontal", "vertical", "size", "area_share"} <= set(result["framing"])
    assert "subject_box" in result
    assert result["background"]["busy"] in (True, False, None)


@pytest.mark.anyio
async def test_measure_framing_omits_background_by_default(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "measure_framing",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "target_subject": "person"},
    )
    result = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "background" not in result


@pytest.mark.anyio
async def test_measure_framing_auto_detects_subject(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "measure_framing",
        arguments={"src": SAMPLE_IMAGE_FILEPATH},
    )
    result = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "aesthetics" in result
    assert result["subject"]  # Moondream2's name for the subject, boxed by Florence-2
    assert "subject_box" in result


@pytest.mark.anyio
async def test_measure_framing_reports_note_when_subject_not_found(
    mcp_client_session: ClientSession, tmp_path: Path
) -> None:
    """Florence-2's grounding is generous even for a nonsense phrase (it still finds *something*
    in a real photo, per detect_objects's own ambiguous-class caveat), so the reliable way to
    trigger the "nothing found" path is a genuinely featureless image, not an implausible phrase.
    """
    blank_filepath = tmp_path / "blank.jpg"
    Image.new("RGB", (64, 64), color=(128, 128, 128)).save(blank_filepath)

    res = await mcp_client_session.call_tool(
        "measure_framing",
        arguments={"src": str(blank_filepath)},
    )
    result = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "note" in result


@pytest.mark.anyio
async def test_spatial_relations_discriminates_same_shaped_objects_by_color(
    mcp_client_session: ClientSession,
) -> None:
    """Locating by color used to fail silently: asking for 'red circle'/'blue circle'/
    'green circle' on a scene with one of each returned the same three boxes for every
    query, so a caller comparing "red circle" to "blue circle" was really comparing one
    object to itself. Taking the single best-scoring match per name fixed it -- this
    pins the three distinct locations and the geometrically correct relations between them.
    """
    res = await mcp_client_session.call_tool(
        "spatial_relations",
        arguments={
            "src": SPATIAL_TOUCH_SEPARATE_FILEPATH,
            "objects": ["red circle", "blue circle", "green circle"],
        },
    )
    data = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert len(data["objects"]) == 3
    boxes = [tuple(obj["box"]) for obj in data["objects"]]
    assert len(set(boxes)) == 3  # each color must land on its own, distinct box

    by_pair = {frozenset((r["a"].split("#")[0], r["b"].split("#")[0])): r for r in data["relations"]}
    red_blue = by_pair[frozenset(("red circle", "blue circle"))]
    red_green = by_pair[frozenset(("red circle", "green circle"))]
    blue_green = by_pair[frozenset(("blue circle", "green circle"))]

    # Constructed to just touch: two circles of radius 60 with centres 120px apart.
    assert red_blue["state"] in ("touching", "overlapping")
    assert red_blue["gap"] < 10
    # Constructed far apart on a 600px-wide canvas.
    assert red_green["state"] == "separate"
    assert red_green["gap"] > 100
    assert blue_green["state"] == "separate"
    assert blue_green["gap"] > 100


@pytest.mark.anyio
async def test_spatial_relations_measures_containment(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "spatial_relations",
        arguments={"src": SPATIAL_CONTAINMENT_FILEPATH, "objects": ["yellow circle", "purple circle"]},
    )
    data = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert len(data["objects"]) == 2
    relation = data["relations"][0]
    # The purple circle is constructed entirely inside the yellow one.
    assert relation["b_inside_a"] > 0.9 or relation["a_inside_b"] > 0.9


@pytest.mark.anyio
async def test_spatial_relations_takes_caller_boxes(mcp_client_session: ClientSession) -> None:
    """`boxes` over the wire, a null entry included: the boxed name is measured where the caller said."""
    src = str(Path(__file__).parent / "spatial_containment.png")
    res = await mcp_client_session.call_tool(
        "spatial_relations", {"src": src, "objects": ["first thing", "second thing"], "boxes": [[2, 2, 40, 40], None]}
    )
    assert not res.is_error, res.content
    data = json.loads(res.content[0].text)  # type: ignore[union-attr]
    boxed = data["objects"][0]
    assert boxed["id"] == "first thing#0" and boxed["box"] == [2, 2, 40, 40]
    assert boxed["box_source"] == "caller" and boxed["score"] is None
    assert all("box_source" not in o for o in data["objects"][1:])

    bad = await mcp_client_session.call_tool(
        "spatial_relations", {"src": src, "objects": ["a", "b"], "boxes": [[2, 2, 40, 40]]}
    )
    assert bad.is_error


@pytest.mark.anyio
async def test_spatial_relations_masks_are_the_measured_masks(mcp_client_session: ClientSession) -> None:
    """Track N 1a: `masks=true` adds each object's SAM2 mask as COCO RLE; the inner circle's mask lies inside the
    outer's, as the measurement says."""
    from fusion_vision_mcp.masks import rle_decode

    res = await mcp_client_session.call_tool(
        "spatial_relations",
        arguments={"src": SPATIAL_CONTAINMENT_FILEPATH, "objects": ["yellow circle", "purple circle"], "masks": True},
    )
    data = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error and data["mask_format"] == "coco_rle"
    a, b = (rle_decode(o["mask"]) for o in data["objects"])
    assert list(a.shape) == [data["image_size"][1], data["image_size"][0]]
    assert a.sum() == data["objects"][0]["area"] and b.sum() == data["objects"][1]["area"]
    inner, outer = (b, a) if a.sum() > b.sum() else (a, b)
    assert (inner & outer).sum() / inner.sum() > 0.9


@pytest.mark.anyio
async def test_detect_objects_masks_follow_the_boxes(mcp_client_session: ClientSession) -> None:
    """Track N 1a: a SAM2 mask per box, index-aligned, each mostly inside its box; boxes unchanged."""
    from fusion_vision_mcp.masks import rle_decode

    args = {"src": SAMPLE_IMAGE_FILEPATH, "object_name": "flower"}
    plain = await mcp_client_session.call_tool("detect_objects", arguments=args)
    res = await mcp_client_session.call_tool("detect_objects", arguments={**args, "masks": True})
    base = json.loads("\n".join(cast(TextContent, c).text for c in plain.content))
    data = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    # SAM 3 is gated on Hugging Face: without a login (as in CI) detect_objects falls back to Grounding DINO,
    # and masks are returned on its boxes too. What is under test is the masks, so either photo detector will do.
    assert not res.is_error and data["detector"] in {"sam3", "grounding_dino"} and data["bboxes"]
    assert data["bboxes"] == base["bboxes"] and data["scores"] == base["scores"]
    assert data["mask_format"] == "coco_rle" and len(data["masks"]) == len(data["bboxes"])
    for rle, (x1, y1, x2, y2) in zip(data["masks"], data["bboxes"], strict=True):
        m = rle_decode(rle)
        assert list(m.shape) == [data["image_size"][1], data["image_size"][0]] and m.sum() > 0
        inside = m[max(0, int(y1) - 2) : int(y2) + 3, max(0, int(x1) - 2) : int(x2) + 3].sum()
        assert inside / m.sum() > 0.9


@pytest.mark.anyio
async def test_estimate_depth_returns_ranks_and_a_map(mcp_client_session: ClientSession) -> None:
    """Track N item 4: DPT-Hybrid's relative depth, a rank per point and a greyscale map on disk."""
    from PIL import Image as PILImage

    args = {"src": SAMPLE_IMAGE_FILEPATH, "points": [[64, 64], [2, 2]], "boxes": [[40, 40, 88, 88]]}
    res = await mcp_client_session.call_tool("estimate_depth", arguments=args)
    data = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error and sorted(p["rank"] for p in data["points"]) == [1, 2]
    assert all(0 <= p["closeness"] <= 1 for p in data["points"]) and data["boxes"][0]["rank"] == 1
    with PILImage.open(data["depth_map_path"]) as im:
        assert im.mode == "L" and list(im.size) == data["image_size"]


@pytest.mark.anyio
async def test_segment_box_outlines_the_flower(mcp_client_session: ClientSession) -> None:
    """Track N 1b: `segment` with a box and no name returns one SAM2 mask inside that box; one click is refused."""
    from fusion_vision_mcp.masks import rle_decode

    box = [20, 20, 108, 108]
    res = await mcp_client_session.call_tool("segment", arguments={"src": SAMPLE_IMAGE_FILEPATH, "box": box})
    data = json.loads("\n".join(cast(TextContent, c).text for c in res.content))
    assert not res.is_error and data["prompt"] == "box" and 0 < data["predicted_iou"] <= 1
    m = rle_decode(data["mask"])
    assert m.sum() > 0 and m[:, :18].sum() == 0 and m[:18].sum() == 0
    one = await mcp_client_session.call_tool("segment", arguments={"src": SAMPLE_IMAGE_FILEPATH, "points": [[64, 64]]})
    assert one.is_error


@pytest.mark.anyio
async def test_detect_objects_cutout_is_a_vitmatte_png(mcp_client_session: ClientSession) -> None:
    """Track N 1b: `cutouts=true` writes the top box's object as an RGBA PNG with a ViTMatte soft edge."""
    import numpy as np
    from PIL import Image as PILImage

    args = {"src": SAMPLE_IMAGE_FILEPATH, "object_name": "flower", "max_boxes": 1, "cutouts": True}
    res = await mcp_client_session.call_tool("detect_objects", arguments=args)
    data = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error and data["cutout_format"] == "png_rgba" and len(data["cutouts"]) == 1
    [cut] = data["cutouts"]
    assert cut["alpha"] == "vitmatte" and "fallback_reason" not in cut
    x1, y1, x2, y2 = cut["box"]
    with PILImage.open(cut["path"]) as im:
        alpha = np.asarray(im)[..., 3]
        assert im.mode == "RGBA" and im.size == (x2 - x1, y2 - y1)
    soft = ((alpha > 0) & (alpha < 255)).sum()
    assert soft > 0 and (alpha == 255).sum() > soft


@pytest.mark.anyio
async def test_spatial_relations_generic_noun_on_blank_canvas_finds_nothing(
    mcp_client_session: ClientSession,
) -> None:
    """Sprint 1: same guard as detect_objects/count_objects, extended to
    spatial_relations's per-object detection call. Without it, a maximally vague name
    on this fixture would come back as a "located" near-full-frame box (score 0.46)
    and be reported as though it were the best-scoring match for that name.
    """
    res = await mcp_client_session.call_tool(
        "spatial_relations",
        arguments={"src": DETECT_BLANK_CANVAS_FILEPATH, "objects": ["object"]},
    )
    data = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert data["objects"] == []
    assert data["relations"] == []
    assert "note" in data


# ---------------------------------------------------------------------------
# v0.7.0 "combine, don't just surface" feature tests.
# ---------------------------------------------------------------------------

#: The project's own banner -- the documented caption-misread case ("FusionVisionMP").
BANNER_IMAGE_FILEPATH = str(TEST_DIR.parent / "FusionVisionMCP-Dark.jpg")


@pytest.mark.anyio
async def test_caption_verify_text_returns_corrections_and_corrected_caption(
    mcp_client_session: ClientSession,
) -> None:
    """`verify_text=true` now also returns `corrections` and `caption_corrected`."""
    res = await mcp_client_session.call_tool(
        "caption",
        arguments={"src": BANNER_IMAGE_FILEPATH, "verify_text": True},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert len(results) == 1
    data = results[0]
    # The v0.6.0 fields are still present ...
    assert "caption" in data
    assert "text_regions" in data
    # ... and v0.7.0 adds the actionable correction layer.
    assert "corrections" in data
    assert "caption_corrected" in data
    assert isinstance(data["corrections"], list)
    assert isinstance(data["caption_corrected"], str)
    # Each correction (if any) is auditable: it names both the misspelt token and
    # the verbatim OCR source it was replaced with.
    for correction in data["corrections"]:
        assert "quoted_in_caption" in correction
        assert "verbatim_from_ocr" in correction
        assert "box" in correction
        assert "similarity" in correction
    # The banner's name is read exactly by the `ocr` engine's spans (Wave 1 CAP-1, V1).
    assert "FusionVisionMCP" in [r["text"] for r in data["text_regions"]]


@pytest.mark.anyio
async def test_caption_verify_objects_returns_checked_objects(mcp_client_session: ClientSession) -> None:
    """`verify_objects=true` returns the unchanged caption plus the SAM 3 split of the COCO objects it names."""
    res = await mcp_client_session.call_tool(
        "caption", arguments={"src": SAMPLE_IMAGE_FILEPATH, "verify_objects": True}
    )
    pages = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert len(pages) == 1
    page = pages[0]
    assert page["caption"]
    for key in ("verified_objects", "unverified_objects", "objects_checked", "verify_objects_note"):
        assert key in page
    assert sorted(page["verified_objects"] + page["unverified_objects"]) == sorted(page["objects_checked"])


@pytest.mark.anyio
async def test_caption_reads_text_by_default(mcp_client_session: ClientSession) -> None:
    """The caption ends with the `ocr` engine's verbatim text, which reads the banner exactly."""
    res = await mcp_client_session.call_tool("caption", arguments={"src": BANNER_IMAGE_FILEPATH})
    caption = cast(TextContent, res.content[0]).text

    assert not res.is_error
    assert 'Visible text: "' in caption
    assert "FusionVisionMCP" in caption.split("Visible text:", 1)[1]


@pytest.mark.anyio
async def test_caption_text_free_image_gets_no_text_line(mcp_client_session: ClientSession) -> None:
    """Negative control: a photo with no text keeps the bare caption, with or without `read_text`."""
    default = await mcp_client_session.call_tool("caption", arguments={"src": SAMPLE_IMAGE_FILEPATH})
    bare = await mcp_client_session.call_tool("caption", arguments={"src": SAMPLE_IMAGE_FILEPATH, "read_text": False})

    assert "Visible text" not in cast(TextContent, default.content[0]).text
    assert cast(TextContent, default.content[0]).text == cast(TextContent, bare.content[0]).text


@pytest.mark.anyio
async def test_caption_starts_with_an_image_type_by_default_and_on_deep(mcp_client_session: ClientSession) -> None:
    """The default caption leads with CLIP's `Image type: <x>.` (one of CAPTION_IMAGE_TYPES), and so does `deep`
    (Wave 1 CAP-4, 2026-12-04) with the same pick; `image_type=false` does not, and the rest is the same."""
    from fusion_vision_mcp.constants import CAPTION_IMAGE_TYPES

    typed = cast(
        TextContent,
        (await mcp_client_session.call_tool("caption", arguments={"src": SAMPLE_IMAGE_FILEPATH})).content[0],
    ).text
    plain = cast(
        TextContent,
        (
            await mcp_client_session.call_tool("caption", arguments={"src": SAMPLE_IMAGE_FILEPATH, "image_type": False})
        ).content[0],
    ).text
    deep = cast(
        TextContent,
        (await mcp_client_session.call_tool("caption", arguments={"src": SAMPLE_IMAGE_FILEPATH, "deep": True})).content[
            0
        ],
    ).text

    head, rest = typed.split(". ", 1)
    assert head.removeprefix("Image type: ") in CAPTION_IMAGE_TYPES
    assert rest == plain
    assert not plain.startswith("Image type:")
    assert deep.startswith(head + ". ")


@pytest.mark.anyio
async def test_caption_read_text_false_returns_bare_caption(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool("caption", arguments={"src": BANNER_IMAGE_FILEPATH, "read_text": False})

    assert not res.is_error
    assert "Visible text" not in cast(TextContent, res.content[0]).text


@pytest.mark.anyio
async def test_count_objects_adds_estimates_on_collapse(mcp_client_session: ClientSession) -> None:
    """The documented flower: separable 'no' and an actionable outline estimate.

    `lfm_check=false` keeps this on the detector's collapsed count the estimate is for: with the LFM steps on, LFM3's
    boxes re-make the count (see `test_count_objects_lfm3_counts_the_sample_flowers_petals`)."""
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "object_name": "petal", "lfm_check": False},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    counted = results[0]
    assert counted["separable"] == "no"
    # v0.7.0: when the outline still carries the lobe pattern, surface it as an
    # estimate rather than only flagging the collapse. `count` is never overwritten.
    assert "estimates" in counted
    assert isinstance(counted["estimates"]["outline"], int)
    assert counted["estimates"]["outline"] > 1
    assert "basis" in counted["estimates"]
    assert "estimates" not in counted or counted["count"] == 1


@pytest.mark.anyio
async def test_count_objects_lfm3_counts_the_sample_flowers_petals(mcp_client_session: ClientSession) -> None:
    """Was `test_count_objects_crop_check_zeroes_the_sample_flower`, a known C3 failure pinned 2026-11-29: on
    onnxruntime 1.30 LFM3-VL's "petal" reply looped one box to its token cap and did not parse, so C1 kept the
    detector's 1, and C3 (LFM3 calling the crop a colour wheel, CLIP agreeing) sent a present object to 0.
    On onnxruntime 1.32 (2026-12-21, the user's decision) LFM3 boxes the petals and the reply parses, so C1 counts
    them and the crop check, which only checks counts of 1 or 2, does not run: the petal is kept, which that pin called
    a fix. The exact number is not pinned (14 on 1.32); a return to a single box or to 0 is what this guards against."""
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "object_name": "petal"},
    )
    counted = json.loads(cast(TextContent, res.content[0]).text)

    assert not res.is_error
    assert counted["count_basis"] == "lfm3_boxes" and counted["count"] >= 2
    assert counted["box_check"]["parse_ok"] and not counted["box_check"]["hit_token_cap"]
    assert counted["count"] == len(counted["bboxes"]) and "crop_check" not in counted


@pytest.mark.anyio
async def test_score_aesthetics_compare_with_returns_relative_shape(
    mcp_client_session: ClientSession,
) -> None:
    """compare_with scores both and reports delta + preferred (identical image -> tie)."""
    res = await mcp_client_session.call_tool(
        "score_aesthetics",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "compare_with": SAMPLE_IMAGE_FILEPATH},
    )
    results = [json.loads(cast(TextContent, c).text) for c in res.content]

    assert not res.is_error
    assert len(results) == 1
    data = results[0]
    assert set(data.keys()) >= {"image", "reference", "delta", "preferred"}
    # The same image scored against itself: delta ~ 0 -> tie.
    assert abs(data["delta"]) < 0.05
    assert data["preferred"] == "tie"
    assert "score" in data["image"]
    assert "score" in data["reference"]


@pytest.mark.anyio
async def test_measure_framing_compare_with_returns_both(
    mcp_client_session: ClientSession,
) -> None:
    """measure_framing compare_with critiques both and reports delta + preferred."""
    res = await mcp_client_session.call_tool(
        "measure_framing",
        arguments={"src": SAMPLE_IMAGE_FILEPATH, "compare_with": SAMPLE_IMAGE_FILEPATH},
    )
    data = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert set(data.keys()) >= {"image", "reference", "delta", "preferred"}
    assert "aesthetics" in data["image"]
    assert "aesthetics" in data["reference"]
    assert abs(data["delta"]) < 0.05
    assert data["preferred"] == "tie"


# ---------------------------------------------------------------------------
# Unit tests for the consensus/agreement helpers.
# These use documented fixture data directly, no model required.
# ---------------------------------------------------------------------------

from fusion_vision_mcp.analysis import _separability, _vqa_consistency


class TestSeparability:
    """Pins _separability against the exact geometry data from the documented failure cases."""

    def test_rosette_collapse_returns_no(self) -> None:
        """The documented flower case: count=1, lobes(by_distance)=1, by_radial=8, agreement=False.

        By_distance found no saddle between overlapping petals (lobes=1); by_radial
        correctly counted 8 lobes from the angular notch pattern. The estimator
        disagreement is itself the signal the count is a structural collapse.
        """
        result = {
            "count": 1,
            "silhouette": {
                "lobes": 1,
                "by_radial": 8,
                "agreement": False,
            },
        }
        assert _separability(result) == "no"

    def test_genuine_singleton_agreement_returns_yes(self) -> None:
        """Count=1 and both estimators agree the outline is one lobe → "yes"."""
        result = {
            "count": 1,
            "silhouette": {
                "lobes": 1,
                "by_radial": 1,
                "agreement": True,
            },
        }
        assert _separability(result) == "yes"

    def test_agreed_multi_lobe_returns_no(self) -> None:
        """Count=1 but both estimators agree on 4 lobes → "no" (collapsed)."""
        result = {
            "count": 1,
            "silhouette": {
                "lobes": 4,
                "by_radial": 4,
                "agreement": True,
            },
        }
        assert _separability(result) == "no"

    def test_multi_detection_returns_yes(self) -> None:
        """Count>1 means the detector separated things → "yes" regardless of silhouette."""
        assert _separability({"count": 5}) == "yes"

    def test_no_silhouette_returns_unknown(self) -> None:
        assert _separability({"count": 1}) == "unknown"

    def test_shattered_returns_unknown(self) -> None:
        result = {"count": 1, "silhouette": {"lobes": 1, "shattered": True}}
        assert _separability(result) == "unknown"

    def test_by_radial_zero_means_not_measured_trusts_by_distance(self) -> None:
        """by_radial=0: a non-rosette shape — by_distance is the only signal."""
        assert _separability({"count": 1, "silhouette": {"lobes": 1, "by_radial": 0, "agreement": False}}) == "yes"
        assert _separability({"count": 1, "silhouette": {"lobes": 3, "by_radial": 0, "agreement": False}}) == "no"


class TestVqaConsistency:
    """Pins _vqa_consistency's typed agreement rule (Gate V5, 2026-11-02) branch by branch."""

    @pytest.mark.parametrize(
        ("question", "answer", "control", "consistent"),
        [
            # Polar: the polarity of the first three words decides; agreed "Yes" is not a default trap any more.
            ("Is the vendor wearing a cap?", "Yes", "Yes, the vendor is wearing a cap.", True),
            ("Is the vendor wearing a cap?", "Yes", "No.", False),
            # Count: numbers, number words, and an absent answer as 0.
            ("How many shrimp are on the noodles?", "There are three shrimp on top.", "3", True),
            ("How many shrimp are on the noodles?", "3", "4", False),
            ("How many dogs are there?", "There are no dogs in the image.", "0", True),
            # One says absent, the other does not.
            ("What colour is the dog?", "There is no dog in the image.", "Brown", False),
            ("What brand is the laptop?", "None", "There is no laptop.", True),
            # Otherwise half of the shorter answer's content words must be in the longer.
            ("What colour are the tongs?", "black", "The tongs are black.", True),
            ("What is written on the shirt?", "PATRIOTS", "GIANTS", False),
            # The pette probe: a defect named against "nothing is wrong".
            (
                "Describe anything wrong in this image.",
                "The image is missing a centerpiece and there is no visible stem or base",
                "Nothing is wrong with this image; it is a beautiful, symmetrical flower arrangement",
                False,
            ),
        ],
    )
    def test_typed_agreement(self, question: str, answer: str, control: str, consistent: bool) -> None:
        r = _vqa_consistency(answer, control, question)
        assert r["consistent"] is consistent
        assert r["confidence"] == ("normal" if consistent else "low")

    def test_judgment_question_answered_none_twice_stays_low(self) -> None:
        """Moondream2's flat-default trap: "None" / "Nothing" to "anything wrong" is not evidence of no defect."""
        assert _vqa_consistency("None", "Nothing", "Is there anything wrong with this image?")["confidence"] == "low"
        assert _vqa_consistency("None", "Nothing", "What colour is the dog?")["confidence"] == "normal"


# ---------------------------------------------------------------------------
# Sprint 5 — automatic clip-art routing regression tests
# ---------------------------------------------------------------------------

CLIPART_SCENE_FILEPATH = str(TEST_DIR / "clipart_scene.png")


@pytest.mark.anyio
async def test_count_objects_auto_routes_clipart_scene_trees(mcp_client_session: ClientSession) -> None:
    """Sprint 5 regression: the tree/house clip-art fixture, called WITHOUT clip_art=true,
    must route automatically to Florence-2 and return the correct tree count.

    The fixture has 2 trees drawn as flat-color triangles.  Without routing, Grounding DINO
    (the previous default) was measured to over-detect on this kind of flat vector art (Sprint 4
    CHANGELOG: 6 instead of 2 trees).  Sprint 5's `choose_count_backend` must detect the
    flat-art nature from pixel statistics (0.050 unique colors/1k px, 87 mean saturation)
    and automatically select Florence-2, which gets the count exactly right.

    `verify_silhouette=False` and `consensus=False` are set to avoid loading SAM2 and to
    keep the result focused on the routing decision under test.
    """
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={
            "src": CLIPART_SCENE_FILEPATH,
            "object_name": "tree",
            "verify_silhouette": False,
            "consensus": False,
        },
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    # Routing metadata must be present when clip_art is not explicitly set
    assert "_routing" in counted
    assert counted["_routing"]["backend"] == "florence2"
    # The flat-art scene has very low color density
    assert counted["_routing"]["unique_colors_per_1k_px"] < 10.0
    # Florence-2 must count the 2 trees correctly
    assert counted["count"] == 2
    assert counted["detector"] == "florence2"
    assert counted["scores"] is None  # Florence-2 grounding head carries no per-box confidence


@pytest.mark.anyio
async def test_count_objects_auto_routes_clipart_scene_houses(mcp_client_session: ClientSession) -> None:
    """Sprint 5 regression: the house count in the same fixture, also WITHOUT clip_art=true.

    The fixture has 3 houses drawn as flat-color rectangles + triangle roofs.  Same routing
    expectation as the tree test above: automatic Florence-2, count == 3.
    """
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={
            "src": CLIPART_SCENE_FILEPATH,
            "object_name": "house",
            "verify_silhouette": False,
            "consensus": False,
        },
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "_routing" in counted
    assert counted["_routing"]["backend"] == "florence2"
    # Florence-2 groups the 3 houses into a single envelope box (detector_count 1); since C1 (2026-11-27) LFM3-VL-2B's
    # own boxes re-make that count, and get the true 3.
    assert counted["detector_count"] == 1
    assert counted["count"] == 3
    assert counted["count_basis"] == "lfm3_boxes"
    assert counted["detector"] == "florence2"


@pytest.mark.anyio
async def test_count_objects_explicit_clip_art_true_bypasses_routing(mcp_client_session: ClientSession) -> None:
    """Explicit clip_art=True must skip routing entirely and go directly to Florence-2.

    The _routing key must NOT be present when clip_art=True is passed explicitly,
    because routing is bypassed -- the caller's explicit intent takes precedence.
    This confirms the Sprint Plan invariant: 'explicit clip_art stays authoritative'.
    """
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={
            "src": CLIPART_SCENE_FILEPATH,
            "object_name": "tree",
            "clip_art": True,
            "verify_silhouette": False,
            "consensus": False,
        },
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    # Explicit clip_art=True bypasses routing -- no _routing metadata
    assert "_routing" not in counted
    assert counted["detector"] == "florence2"
    assert counted["count"] == 2


@pytest.mark.anyio
async def test_count_objects_real_photo_routes_to_grounding_dino(mcp_client_session: ClientSession) -> None:
    """Sprint 5 regression: sample.jpg (real photograph) must auto-route to Grounding DINO.

    The flower photo has ~384 unique colors/1k px, well above the threshold of 10.
    The routing metadata must confirm Grounding DINO was selected and the result must
    include scores (Grounding DINO provides per-box confidences; Florence-2 does not).
    """
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={
            "src": SAMPLE_IMAGE_FILEPATH,
            "object_name": "petal",
            "verify_silhouette": False,
            "consensus": False,
        },
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "_routing" in counted
    assert counted["_routing"]["backend"] == "grounding_dino"
    # Real photo must have high color density
    assert counted["_routing"]["unique_colors_per_1k_px"] >= 65.0
    # Grounding DINO provides per-box scores: in `scores`, or in `detector_boxes` when LFM3's boxes made the count (C1).
    lfm3 = counted["count_basis"] == "lfm3_boxes"
    gd_scores = counted["detector_boxes"]["scores"] if lfm3 else counted["scores"]
    assert isinstance(gd_scores, list)
    # The LFM presence check (default on at the default threshold) moves a count by at most one, and says so;
    # C1 then re-makes a count of 1 or more from LFM3's boxes, recording the basis it replaced.
    basis = counted["box_check"]["replaced_basis"] if lfm3 else counted["count_basis"]
    assert basis in ("detector", "presence_veto", "presence_rescue")
    if not lfm3:
        assert abs(counted["count"] - counted["detector_count"]) <= 1
    assert counted["count"] == len(counted["bboxes"])


@pytest.mark.anyio
async def test_count_objects_can_skip_the_lfm_check(mcp_client_session: ClientSession) -> None:
    res = await mcp_client_session.call_tool(
        "count_objects",
        arguments={
            "src": SAMPLE_IMAGE_FILEPATH,
            "object_name": "petal",
            "verify_silhouette": False,
            "lfm_check": False,
        },
    )
    counted = json.loads("\n".join(cast(TextContent, c).text for c in res.content))

    assert not res.is_error
    assert "detector_count" not in counted and "count_check" not in counted


@pytest.mark.anyio
async def test_size_cross_check_picks_the_extreme_circle_from_detect_objects_boxes(
    mcp_client_session: ClientSession,
) -> None:
    """`query_image`'s size cross-check takes max/min box area over `detect_objects`' detection (SAM 3 on this flat
    image). Three red circles of radius 40, 70 and 120 (x centres 90, 260, 500): the extremes must be the right ones."""
    res = await mcp_client_session.call_tool(
        "detect_objects", arguments={"src": SIZE_THREE_CIRCLES_FILEPATH, "object_name": "circle"}
    )
    data = json.loads(chr(10).join(cast(TextContent, c).text for c in res.content))
    assert not res.is_error and len(data["bboxes"]) >= 3, data

    def area(b: list[float]) -> float:
        return (b[2] - b[0]) * (b[3] - b[1])

    largest, smallest = max(data["bboxes"], key=area), min(data["bboxes"], key=area)
    assert (largest[0] + largest[2]) / 2 == pytest.approx(500, abs=25)
    assert (smallest[0] + smallest[2]) / 2 == pytest.approx(90, abs=25)
