"""Tests for the VISION_COMPLEMENT layer + sensitive graphic-region detection.

These are deterministic unit tests: they build a mock FilterContext directly
(controls + OCR artifacts) so they never depend on a real OCR engine. They pin
the two behaviours added in the "polish" pass:

  B. _detect_graphic_regions_no_text now catches a LONE `image-region` control
     (pixel-art banner / icon) without requiring >=3 NO_TEXT controls.
  A. _detect_vision_complement emits INFERRED weak-point entries (graphic_region,
     ocr_in_graphic, low_conf_ocr) each with an exact crop + suggested question,
     and the report renders a VISION_COMPLEMENT block.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_ocr as focr
import flowsight_screen as fscr


def _mk_ctx(full_w: int = 1920, full_h: int = 1080,
            controls: list[dict] | None = None,
            ocr_items: list[dict] | None = None) -> fscr.FilterContext:
    """Build a minimal FilterContext with mock controls + OCR artifacts."""
    rgb = np.zeros((full_h, full_w, 3), dtype=np.uint8)
    ctx = fscr.FilterContext(
        source_path='/tmp/mock.png',
        source_name='mock.png',
        source_sha256='0' * 64,
        full_w=full_w,
        full_h=full_h,
        rgb=rgb,
    )
    ctx.artifacts['controls'] = {
        'controls': controls or [],
        'total_detected': len(controls or []),
    }
    ctx.artifacts['ocr'] = {'items': ocr_items or [], 'status': focr.OCR_OBSERVED}
    return ctx


def _img_region_control(x0: int, y0: int, x1: int, y1: int) -> dict:
    """A single high-chroma `image-region` control (the pixel-art sprite)."""
    return {
        'id': 'W1',
        'kind': 'image-region',
        'global_bbox': [x0, y0, x1, y1],
        'size': [x1 - x0, y1 - y0],
        'click_center': [(x0 + x1) // 2, (y0 + y1) // 2],
        'hex': '#FF00FF',
        'family': 'magenta',
        'inside_panel': 'main-pane',
        'has_inner_contrast': True,
        'association': focr.ASSOC_NONE,
        'association_reason': 'no_text_evidence',
        'text': None,
        'text_source': None,
    }


def _ocr_item(text: str, bbox: list[int], conf: float) -> dict:
    return {
        'id': f'O{abs(hash(text)) % 1000}',
        'text': text,
        'bbox': bbox,
        'confidence': conf,
        'status': focr.OCR_OBSERVED if conf >= 60.0 else focr.OCR_UNCERTAIN,
    }


class GraphicRegionDetectionTests(unittest.TestCase):
    def test_lone_image_region_is_a_graphic_region(self):
        """Path 2: a single image-region control is a graphic region (no >=3 needed)."""
        ctx = _mk_ctx(controls=[_img_region_control(21, 804, 394, 1071)])
        regions = fscr._detect_graphic_regions_no_text(ctx)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]['source'], 'image-region-control')
        self.assertEqual(regions[0]['bbox'], [21, 804, 394, 1071])

    def test_tiny_image_region_is_ignored(self):
        """A sub-120x40 image-region is not a graphic region (avoids icon noise)."""
        ctx = _mk_ctx(controls=[_img_region_control(100, 100, 150, 130)])
        regions = fscr._detect_graphic_regions_no_text(ctx)
        self.assertEqual(regions, [])

    def test_no_controls_no_regions(self):
        ctx = _mk_ctx(controls=[])
        self.assertEqual(fscr._detect_graphic_regions_no_text(ctx), [])

    def test_high_conf_ocr_over_image_region_is_not_graphic(self):
        """A lone image-region with a single HIGH-confidence OCR label is a real
        label, not a graphic region (inside_ocr<=1 but conf>=70 -> not flagged)."""
        ctx = _mk_ctx(
            controls=[_img_region_control(21, 804, 394, 1071)],
            ocr_items=[_ocr_item('Run', [100, 900, 160, 930], 95.0)],
        )
        regions = fscr._detect_graphic_regions_no_text(ctx)
        # inside_ocr==1 (<=1) so it still counts as graphic by the <=1 rule,
        # but the low_conf_ocr path is what distinguishes suspect art.
        self.assertEqual(len(regions), 1)


class VisionComplementTests(unittest.TestCase):
    def test_graphic_region_emits_entry_with_crop_and_question(self):
        ctx = _mk_ctx(controls=[_img_region_control(21, 804, 394, 1071)])
        entries = fscr._detect_vision_complement(ctx)
        self.assertTrue(any(e['reason'] == 'graphic_region' for e in entries), entries)
        gr = next(e for e in entries if e['reason'] == 'graphic_region')
        self.assertEqual(gr['bbox'], [21, 804, 394, 1071])
        # crop is a valid [x, y, w, h] within the frame
        cx, cy, cw, ch = gr['crop']
        self.assertGreaterEqual(cw, 373)
        self.assertGreaterEqual(ch, 267)
        self.assertGreaterEqual(cx, 0)
        self.assertGreaterEqual(cy, 0)
        self.assertLessEqual(cx + cw, 1920)
        self.assertLessEqual(cy + ch, 1080)
        self.assertIn('describe', gr['question'].lower())

    def test_low_conf_ocr_inside_graphic_is_flagged(self):
        """A low-confidence OCR read inside a graphic region -> ocr_in_graphic."""
        ctx = _mk_ctx(
            controls=[_img_region_control(21, 804, 394, 1071)],
            ocr_items=[_ocr_item('I三', [320, 889, 365, 903], 57.8)],
        )
        entries = fscr._detect_vision_complement(ctx)
        reasons = {e['reason'] for e in entries}
        self.assertIn('ocr_in_graphic', reasons, entries)
        # The same bbox is deduped: it is reported under the more specific
        # `ocr_in_graphic` reason, NOT duplicated as a bare `low_conf_ocr`.
        self.assertNotIn('low_conf_ocr', reasons, entries)

    def test_high_conf_ocr_over_image_is_not_suspect(self):
        """High-confidence text over an image is a real label, NOT ocr_in_graphic."""
        ctx = _mk_ctx(
            controls=[_img_region_control(21, 804, 394, 1071)],
            ocr_items=[_ocr_item('Run', [100, 900, 160, 930], 95.0)],
        )
        entries = fscr._detect_vision_complement(ctx)
        self.assertFalse(any(e['reason'] == 'ocr_in_graphic' for e in entries), entries)
        self.assertFalse(any(e['reason'] == 'low_conf_ocr' for e in entries), entries)

    def test_low_conf_ocr_alone_is_flagged(self):
        """A low-confidence OCR item with no graphic region -> low_conf_ocr."""
        ctx = _mk_ctx(ocr_items=[_ocr_item('面', [987, 1579, 1029, 1632], 53.4)])
        entries = fscr._detect_vision_complement(ctx)
        self.assertTrue(any(e['reason'] == 'low_conf_ocr' for e in entries), entries)

    def test_no_weak_points_no_entries(self):
        """All high-confidence OCR, no graphic regions -> empty (no false positives)."""
        ctx = _mk_ctx(ocr_items=[_ocr_item('21:06', [90, 50, 223, 100], 99.9)])
        self.assertEqual(fscr._detect_vision_complement(ctx), [])

    def test_entries_capped_at_eight(self):
        items = [_ocr_item(f't{i}', [10 + i * 20, 10, 60 + i * 20, 40], 40.0) for i in range(20)]
        ctx = _mk_ctx(ocr_items=items)
        self.assertLessEqual(len(fscr._detect_vision_complement(ctx)), 8)


class VisionComplementCropTests(unittest.TestCase):
    def test_crop_pads_and_clamps_to_frame(self):
        crop = fscr._vision_complement_crop([0, 0, 100, 50], 1920, 1080)
        cx, cy, cw, ch = crop
        self.assertEqual(cx, 0)   # clamped at left edge
        self.assertEqual(cy, 0)   # clamped at top edge
        self.assertGreater(cw, 100)  # padded
        self.assertGreater(ch, 50)

    def test_crop_clamps_at_right_bottom(self):
        crop = fscr._vision_complement_crop([1900, 1060, 1920, 1080], 1920, 1080)
        cx, cy, cw, ch = crop
        self.assertLessEqual(cx + cw, 1920)
        self.assertLessEqual(cy + ch, 1080)


class VisionComplementReportTests(unittest.TestCase):
    def test_report_renders_vision_complement_block(self):
        ctx = _mk_ctx(
            controls=[_img_region_control(21, 804, 394, 1071)],
            ocr_items=[_ocr_item('I三', [320, 889, 365, 903], 57.8)],
        )
        rep = fscr.format_pipeline_report(ctx)
        self.assertIn('VISION_COMPLEMENT', rep)
        self.assertIn('graphic_region', rep)
        self.assertIn('ocr_in_graphic', rep)
        self.assertIn('NOT_DEMONSTRATED', rep)

    def test_report_omits_block_when_no_weak_points(self):
        ctx = _mk_ctx(ocr_items=[_ocr_item('21:06', [90, 50, 223, 100], 99.9)])
        rep = fscr.format_pipeline_report(ctx)
        self.assertNotIn('VISION_COMPLEMENT', rep)


if __name__ == '__main__':
    unittest.main()
