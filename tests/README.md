# Tests and their fixtures

Run the fast tests (no models needed) from the repository root:

```
uv run --extra cpu --extra ocr-specialist --extra iqa --with pytest --with anyio pytest tests -q --ignore=tests/test_server.py
```

`test_server.py` starts the real server and downloads and runs its models. Run it with nothing else heavy open.

The files below are inputs the tests depend on. Tests check exact text, counts, sizes or pixel positions in them, so do
not resize, re-save or replace one without updating the tests named beside it. The server never reads this folder, and
the released bundle leaves it out.

## Photos and pictures

| File | What it is for | Used by | Origin |
| --- | --- | --- | --- |
| `sample.jpg` | A 128x128 picture of a magnolia flower with no text. The general-purpose input, also used for the first check in the main README; `ocr` must return nothing for it. Resizing, re-saving or mirroring it can make `ocr` read the flower as a character | `test_images`, `test_ppocr_engine`, `test_routing`, `test_tool_errors`, `test_server` | AI-generated for this project with Google's Nano Banana 3, then mirrored, cropped and resized |
| `sample.pdf` | The same picture as a PDF; it must give the same results | `test_images`, `test_server` | Made from `sample.jpg` |
| `defect_test6.jpg` | Input for `query_image(structured_analysis=true)`. The test checks the shape of the report, not what it finds, so any similar picture would do | `test_server` | Added in this project; source not recorded |
| `count_cluttered_target.png` | One yellow star among look-alike shapes. `count_objects` must answer 1 by default, and more than 1 at the old fixed threshold (0.15) with `adaptive_threshold=false`. A replacement must do both | `test_server` | Added in this project; source not recorded |

## Drawn test images

| File | What it is for | Used by |
| --- | --- | --- |
| `clipart_scene.png` | Flat drawing with 2 trees and 3 houses: must be recognised as flat art and counted correctly | `test_routing`, `test_server` |
| `detect_blank_canvas.png` | Nearly empty canvas: a vague name such as "object" must find nothing | `test_query_policy`, `test_server` |
| `size_three_circles.png` | Red circles of three sizes: the largest and smallest must be found in the right places | `test_server` |
| `spatial_touch_separate.png` | Shapes that touch and shapes that do not | `test_server` |
| `spatial_containment.png` | One circle inside another | `test_server` |
| `table_ruled_grid.png` | A fully ruled table for `ocr(tables=...)` | `test_tables`, `test_server` |
| `layout_two_column.png`, `layout_two_column_ruled.png`, `layout_three_column.png` | Pages that must be split into columns, at exact positions | `test_layout` (the first also `test_server`, `test_http_transport`) |
| `layout_paragraph.png`, `layout_small_text_paragraph.png`, `layout_table.png` | Pages that must not be split into columns | `test_layout` (the first also `test_ppocr_engine`) |

## Recorded answers (`*_replay.json`)

Model replies and the decisions made from them, recorded when each feature was measured. The tests replay them to check
that the code still decides the same way, without loading a model. Do not edit them by hand; a new recording is needed
only when the feature itself is measured again.

| File | Feature | Used by |
| --- | --- | --- |
| `c1_lfm3_replay.json` | Counting from the second model's boxes | `test_lfm3_count` |
| `c3_crop_check_replay.json`, `p2_replay.json` | Checking low counts on a crop | `test_crop_check` |
| `ot0_replay.json` | Merging the second reading into `ocr` | `test_ppocr_engine` |
| `q2f_replay.json` | `query_image(verify_presence=true)` | `test_verify_presence` |
| `tables_replay.json` | Which tables `ocr(tables=true)` keeps | `test_tables` |
| `vqa_calibrator_replay.json` | `query_image`'s answer confidence | `test_vqa_confidence` |
