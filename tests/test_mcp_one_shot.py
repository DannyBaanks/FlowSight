"""One-shot preset + VISION_COMPLEMENT exposed to MCP / JSON consumers.

Pins the wiring added so agents that only talk MCP (e.g. ISyCode) get the same
single-call preset as the CLI `--one-shot`, can query VISION_COMPLEMENT with a
selector, and receive it in `--json` output. Deterministic: OCR-dependent paths
are mocked or patched so the suite does not depend on a built OCR engine.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_ocr as focr
import flowsight_screen as fscr
from test_vision_complement import _img_region_control, _mk_ctx, _ocr_item


class OneShotPresetTests(unittest.TestCase):
    def test_explicit_backend_is_respected(self):
        self.assertEqual(
            fscr.one_shot_vf('rapidocr'),
            'theme,layout,controls,ocr=backend=rapidocr,ui_map',
        )

    def test_prefers_zig_when_built(self):
        with mock.patch.object(focr, 'detect_zig_ocr_engine', return_value=('/bin/z', '/a.fsoa', 'z')):
            self.assertIn('ocr=backend=zig', fscr.one_shot_vf())

    def test_falls_back_to_auto_without_zig(self):
        with mock.patch.object(focr, 'detect_zig_ocr_engine', return_value=(None, None, 'absent')):
            self.assertIn('ocr=backend=auto', fscr.one_shot_vf())

    def test_preset_limits(self):
        self.assertGreaterEqual(fscr.ONE_SHOT_MAX_CHARS, 16000)
        self.assertGreaterEqual(fscr.ONE_SHOT_OCR_LIMIT, 150)


class VisionComplementSelectorTests(unittest.TestCase):
    def test_selector_lists_graphic_region_with_crop(self):
        ctx = _mk_ctx(controls=[_img_region_control(21, 804, 394, 1071)])
        out = fscr.query_canonical(ctx, 'vision_complement')
        self.assertIn('VISION_COMPLEMENT (INFERRED', out)
        self.assertIn('reason=graphic_region', out)
        self.assertIn('crop=[', out)
        self.assertIn('vlm_probe=question=', out)

    def test_short_alias_vc(self):
        ctx = _mk_ctx(controls=[_img_region_control(21, 804, 394, 1071)])
        self.assertEqual(
            fscr.query_canonical(ctx, 'vc'),
            fscr.query_canonical(ctx, 'vision_complement'),
        )

    def test_no_weak_points_is_explicit(self):
        ctx = _mk_ctx(ocr_items=[_ocr_item('Guardar', [100, 100, 180, 120], 98.0)])
        out = fscr.query_canonical(ctx, 'vision_complement')
        self.assertIn('no weak points', out)

    def test_low_conf_ocr_is_listed(self):
        ctx = _mk_ctx(ocr_items=[_ocr_item('x?', [500, 40, 520, 56], 30.0)])
        out = fscr.query_canonical(ctx, 'vision_complement')
        self.assertIn('reason=low_conf_ocr', out)

    def test_requires_controls_or_ocr(self):
        ctx = _mk_ctx()
        ctx.artifacts.pop('controls')
        ctx.artifacts.pop('ocr')
        with self.assertRaises(fscr.FilterDeny):
            fscr.query_canonical(ctx, 'vision_complement')

    def test_unknown_selector_mentions_vision_complement(self):
        ctx = _mk_ctx()
        with self.assertRaises(fscr.FilterDeny) as cm:
            fscr.query_canonical(ctx, 'nope')
        self.assertIn('vision_complement', str(cm.exception))


class _ImageCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.img = Path(self.tmp.name) / 'screen.png'
        im = Image.new('RGB', (800, 600), (30, 30, 40))
        d = ImageDraw.Draw(im)
        d.rectangle((100, 100, 300, 200), fill=(100, 200, 100))
        d.text((120, 130), 'Test Button', fill=(255, 255, 255))
        im.save(self.img, format='PNG')

    def tearDown(self):
        self.tmp.cleanup()


class McpOneShotTests(_ImageCase):
    def test_one_shot_overrides_vf(self):
        import flowsight_mcp as fmcp

        preset = 'theme,layout,controls,ui_map'
        with mock.patch.object(fscr, 'one_shot_vf', return_value=preset):
            out = fmcp.flowsight_screen_run(str(self.img), vf='theme,text_bands', one_shot=True)
        pipeline = next(line for line in out.splitlines() if line.startswith('PIPELINE'))
        self.assertIn('ui_map', pipeline)
        self.assertIn('controls', pipeline)
        self.assertNotIn('text_bands', pipeline)

    def test_default_keeps_vf(self):
        import flowsight_mcp as fmcp

        out = fmcp.flowsight_screen_run(str(self.img), vf='theme,layout')
        pipeline = next(line for line in out.splitlines() if line.startswith('PIPELINE'))
        self.assertNotIn('ui_map', pipeline)


class CliJsonTests(_ImageCase):
    def _run_json(self, vf: str) -> dict:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fscr.main(['-i', str(self.img), '-vf', vf, '--json'])
        self.assertEqual(rc, 0)
        return json.loads(buf.getvalue())

    def test_json_includes_vision_complement_when_controls_run(self):
        payload = self._run_json('theme,layout,controls')
        self.assertIn('vision_complement', payload)
        self.assertIsInstance(payload['vision_complement'], list)

    def test_json_omits_vision_complement_without_controls_or_ocr(self):
        payload = self._run_json('theme,layout')
        self.assertNotIn('vision_complement', payload)


if __name__ == '__main__':
    unittest.main()
