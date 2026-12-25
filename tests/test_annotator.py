"""Unit tests for the bounding-box annotator.

Pure PIL: no model is downloaded and nothing is inferred, so these run in the fast
suite alongside the geometry and layout tests.
"""

import os
from pathlib import Path

import pytest
from PIL import Image

from fusion_vision_mcp.annotator import save_annotated_image


def _image(mode: str = "RGB", size: tuple[int, int] = (80, 60)) -> Image.Image:
    fill: object = "white"
    if mode == "L":
        fill = 255
    elif mode == "P":
        fill = 0
    return Image.new(mode, size, fill)  # type: ignore[arg-type]


def test_returns_an_absolute_path_to_a_readable_jpeg() -> None:
    path = save_annotated_image(_image(), [[10, 10, 40, 40]])

    assert Path(path).is_absolute()
    assert Path(path).exists()
    with Image.open(path) as written:
        assert written.format == "JPEG"


def test_boxes_are_actually_drawn() -> None:
    """A blank page and an annotated one must not be the same pixels."""
    blank = _image()
    path = save_annotated_image(blank, [[10, 10, 40, 40]])

    with Image.open(path) as written:
        assert written.convert("RGB").tobytes() != blank.convert("RGB").tobytes()


def test_source_image_is_not_mutated() -> None:
    """The annotator draws on a copy; the caller's image must be untouched."""
    original = _image()
    before = original.tobytes()

    save_annotated_image(original, [[10, 10, 40, 40]], ["thing"])

    assert original.tobytes() == before


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_every_input_mode_survives_the_jpeg_encode(mode: str) -> None:
    """JPEG cannot encode an alpha channel.

    `get_images` does not normalise mode, so any transparent PNG reached this function
    as RGBA and raised `OSError: cannot write mode RGBA as JPEG` -- a crash on
    `detect_objects(return_annotated=true)` for a perfectly ordinary input. No test
    fixture in this repo has an alpha channel, which is why it went unnoticed.
    """
    path = save_annotated_image(_image(mode), [[5, 5, 30, 30]], ["label"])

    assert Path(path).exists()


def test_no_boxes_still_produces_an_image() -> None:
    path = save_annotated_image(_image(), [])

    assert Path(path).exists()


def test_more_boxes_than_labels_does_not_raise() -> None:
    """Labels are index-matched and may be shorter; the extra boxes go unlabelled."""
    path = save_annotated_image(_image(), [[5, 5, 20, 20], [30, 30, 50, 50]], ["only one"])

    assert Path(path).exists()


def test_each_call_writes_a_distinct_file() -> None:
    """Filenames carry a uuid suffix, so concurrent calls cannot clobber each other."""
    first = save_annotated_image(_image(), [[5, 5, 20, 20]])
    second = save_annotated_image(_image(), [[5, 5, 20, 20]])

    assert first != second


# ---- Output_And_Ingestion_Plan step 16 ------------------------------------------------------------------------------


def test_a_result_with_no_box_gets_a_null_path() -> None:
    from fusion_vision_mcp.analysis import _attach_annotated_images

    results: list[dict] = [{"bboxes": []}, {"bboxes": [[1, 1, 20, 20]], "labels": ["cup"], "scores": [0.8]}]
    _attach_annotated_images([_image(), _image()], results, top_first=True)
    assert results[0]["annotated_image_path"] is None
    assert Path(results[1]["annotated_image_path"]).exists()


def test_a_box_on_the_top_edge_keeps_its_label_inside_the_image() -> None:
    """The label goes inside the box when there is no room above it, so it is drawn, not clipped off."""
    blank = _image(size=(200, 120))
    path = save_annotated_image(blank, [[20, 0, 120, 80]], ["cat"], [0.9])
    with Image.open(path) as written:
        rgb = written.convert("RGB")
    # Label background (cyan) just inside the top edge, right of the box's left side.
    r, g, b = rgb.getpixel((30, 4))
    assert b > 120 and g > 120 and r < 120  # cyan, allowing for JPEG


def test_lines_and_labels_scale_with_the_image() -> None:
    def line_width(size: tuple[int, int]) -> int:
        path = save_annotated_image(_image(size=size), [[size[0] // 4, size[1] // 2, size[0] // 2, size[1] - 5]])
        with Image.open(path) as written:
            rgb = written.convert("RGB")
        y = size[1] * 3 // 4
        return sum(1 for x in range(size[0] // 4 - 2, size[0] // 4 + 40) if rgb.getpixel((x, y))[0] < 150)

    assert line_width((3000, 2000)) > line_width((300, 200))


def test_top_and_candidate_boxes_differ_in_colour() -> None:
    from fusion_vision_mcp.annotator import CANDIDATE_COLOUR, TOP_COLOUR

    assert TOP_COLOUR != CANDIDATE_COLOUR
    path = save_annotated_image(_image(size=(200, 200)), [[50, 50, 90, 90], [120, 120, 180, 180]], top_first=True)
    with Image.open(path) as written:
        rgb = written.convert("RGB")
    top, candidate = rgb.getpixel((50, 70)), rgb.getpixel((120, 150))
    assert top[2] > 150 and candidate[2] < 100  # cyan has blue, amber does not


def test_old_annotated_files_are_pruned(tmp_path: Path) -> None:

    from fusion_vision_mcp.annotator import ANNOTATED_KEEP_SECONDS, prune_annotated

    old = tmp_path / "annotated_old.jpg"
    old_depth = tmp_path / "depth_old.png"
    new = tmp_path / "annotated_new.jpg"
    other = tmp_path / "keep.txt"
    for f in (old, old_depth, new, other):
        f.write_bytes(b"x")
    now = 1_000_000_000.0
    os.utime(old, (now - ANNOTATED_KEEP_SECONDS - 60,) * 2)
    os.utime(old_depth, (now - ANNOTATED_KEEP_SECONDS - 60,) * 2)
    os.utime(new, (now - 60,) * 2)
    os.utime(other, (now - 10 * ANNOTATED_KEEP_SECONDS,) * 2)
    assert prune_annotated(str(tmp_path), now=now) == 2
    assert not old.exists() and not old_depth.exists() and new.exists() and other.exists()


def test_the_temp_folder_is_named_per_user_where_users_share_one(monkeypatch: pytest.MonkeyPatch) -> None:
    from fusion_vision_mcp import annotator

    monkeypatch.setattr(annotator.os, "getuid", lambda: 1234, raising=False)
    assert os.path.basename(annotator._temp_dir()) == ".fusion_vision_temp_1234"
    monkeypatch.delattr(annotator.os, "getuid")
    assert os.path.basename(annotator._temp_dir()) == ".fusion_vision_temp"


def test_a_temp_folder_of_another_user_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fusion_vision_mcp import annotator

    folder = tmp_path / "out"
    folder.mkdir()
    owner = os.lstat(folder).st_uid
    monkeypatch.setattr(annotator, "_temp_dir", lambda: str(folder))
    monkeypatch.setattr(annotator.os, "getuid", lambda: owner, raising=False)
    assert annotator._ready_temp_dir() == str(folder)
    monkeypatch.setattr(annotator.os, "getuid", lambda: owner + 1, raising=False)
    with pytest.raises(OSError, match="belongs to another user"):
        annotator._ready_temp_dir()
