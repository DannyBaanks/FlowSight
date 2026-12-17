"""Determinism guarantees: same image + same -vf chain => same canonical output.

Covers the canonical report / JSON (no timings, no cache flag, content_sha256
fingerprint), the MCP `canonical=true` switch, and a cross-process check with
different PYTHONHASHSEED values. OCR is mocked so the suite does not depend on a
built OCR engine; tests/test_ocr_determinism.py covers the real engines.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import flowsight_ocr as focr
import flowsight_screen as fscr

SHOTS = ROOT / 'evidence' / 'm5' / 'seven_shots'
NO_OCR_VF = 'theme,layout,controls,text_bands,ui_map=48:20'

_tick = itertools.count(1)


def _fake_ocr(rgb, offset_x=0, offset_y=0, source_frame='', lang='eng', **_kw):
    """Same text every call, but a different elapsed_ms / cache value each time."""
    n = next(_tick)
    return {
        'status': focr.OCR_OBSERVED,
        'engine': 'fake-ocr/1',
        'confidence_scale': 'fake',
        'source_frame': source_frame,
        'lang': lang,
        'preprocessing': 'none',
        'detail': '1 line(s) extracted via fake OCR',
        'items': [{
            'id': 'O0', 'text': 'Save', 'bbox': [offset_x + 10, offset_y + 10, offset_x + 60, offset_y + 30],
            'confidence': 91.0, 'min_word_confidence': 91.0, 'confidence_scale': 'fake',
            'engine': 'fake-ocr/1', 'source_frame': source_frame, 'status': focr.OCR_OBSERVED,
        }],
        'elapsed_ms': float(n),
        'zig_ocr_ms': float(n) / 2,
        'cache': 'HIT' if n % 2 else 'MISS',
    }


class StripVolatileTests(unittest.TestCase):
    def test_removes_nested_timing_and_cache_keys(self):
        obj = {'a': 1, 'ms': 3.2, 'cache': 'HIT', 'inner': [{'elapsed_ms': 1, 'zig_ocr_ms': 2, 'text': 'x'}]}
        self.assertEqual(fscr.strip_volatile(obj), {'a': 1, 'inner': [{'text': 'x'}]})

    def test_does_not_mutate_input(self):
        obj = {'trace': [{'filter': 'theme', 'ms': 1.0}]}
        fscr.strip_volatile(obj)
        self.assertEqual(obj['trace'][0]['ms'], 1.0)

    def test_canonical_json_is_key_order_independent(self):
        self.assertEqual(fscr.canonical_json({'b': 1, 'a': 2}), fscr.canonical_json({'a': 2, 'b': 1}))


class _SyntheticImage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.img = Path(self.tmp.name) / 'screen.png'
        im = Image.new('RGB', (800, 600), (30, 30, 40))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 799, 40), fill=(50, 50, 60))
        d.rectangle((100, 100, 300, 160), fill=(60, 120, 220))
        d.text((120, 120), 'Save', fill=(255, 255, 255))
        im.save(self.img, format='PNG')

    def tearDown(self):
        self.tmp.cleanup()


class CanonicalReportTests(_SyntheticImage):
    def test_same_image_gives_byte_identical_canonical_report(self):
        reps = [
            fscr.format_pipeline_report(fscr.run_pipeline(self.img, vf=NO_OCR_VF), canonical=True)
            for _ in range(3)
        ]
        self.assertEqual(len(set(reps)), 1)

    def test_canonical_report_has_no_timings_and_has_fingerprint(self):
        ctx = fscr.run_pipeline(self.img, vf=NO_OCR_VF)
        rep = fscr.format_pipeline_report(ctx, canonical=True)
        self.assertNotRegex(rep, r'\d+(\.\d+)?ms')
        fp_line = next(line for line in rep.splitlines() if line.startswith('FINGERPRINT:'))
        self.assertIn(f'content_sha256={fscr.content_fingerprint(ctx)}', fp_line)
        self.assertIn('deterministic=yes', fp_line)

    def test_default_report_keeps_timings(self):
        rep = fscr.format_pipeline_report(fscr.run_pipeline(self.img, vf=NO_OCR_VF))
        self.assertRegex(rep, r'PIPELINE \([\d.]+ms\)')
        self.assertNotIn('FINGERPRINT:', rep)

    def test_fingerprint_ignores_ocr_timing_and_cache(self):
        a = fscr.run_pipeline(self.img, vf='layout,controls,ocr', ocr_provider=_fake_ocr)
        b = fscr.run_pipeline(self.img, vf='layout,controls,ocr', ocr_provider=_fake_ocr)
        self.assertNotEqual(a.artifacts['ocr']['elapsed_ms'], b.artifacts['ocr']['elapsed_ms'])
        self.assertEqual(fscr.content_fingerprint(a), fscr.content_fingerprint(b))
        self.assertEqual(
            fscr.format_pipeline_report(a, canonical=True),
            fscr.format_pipeline_report(b, canonical=True),
        )

    def test_fingerprint_changes_with_pixels(self):
        a = fscr.content_fingerprint(fscr.run_pipeline(self.img, vf=NO_OCR_VF))
        im = Image.open(self.img).convert('RGB')
        ImageDraw.Draw(im).rectangle((400, 300, 600, 360), fill=(220, 60, 60))
        im.save(self.img, format='PNG')
        b = fscr.content_fingerprint(fscr.run_pipeline(self.img, vf=NO_OCR_VF))
        self.assertNotEqual(a, b)

    def test_fingerprint_changes_with_chain(self):
        a = fscr.content_fingerprint(fscr.run_pipeline(self.img, vf='theme,layout'))
        b = fscr.content_fingerprint(fscr.run_pipeline(self.img, vf='theme,layout,controls'))
        self.assertNotEqual(a, b)

    def test_nondeterministic_filter_is_flagged(self):
        ctx = fscr.run_pipeline(self.img, vf='theme')
        self.assertTrue(fscr.pipeline_is_deterministic(ctx))
        ctx.trace.append({'filter': 'vlm_probe', 'params': {}, 'ms': 1.0})
        self.assertFalse(fscr.pipeline_is_deterministic(ctx))
        self.assertIn('deterministic=no', fscr.format_pipeline_report(ctx, canonical=True))

    def test_canonical_query_strips_volatile_keys(self):
        ctx = fscr.run_pipeline(self.img, vf='layout,controls,ocr', ocr_provider=_fake_ocr)
        out = fscr.query_canonical(ctx, 'ocr', canonical=True)
        self.assertNotIn('elapsed_ms', out)
        self.assertNotIn('"cache"', out)
        self.assertIn('elapsed_ms', fscr.query_canonical(ctx, 'ocr'))


class CanonicalCliTests(_SyntheticImage):
    def _cli(self, *extra: str) -> str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fscr.main(['-i', str(self.img), '-vf', NO_OCR_VF, *extra])
        self.assertEqual(rc, 0)
        return buf.getvalue()

    def test_canonical_json_is_stable_and_has_fingerprint(self):
        a, b = self._cli('--json', '--canonical'), self._cli('--json', '--canonical')
        self.assertEqual(a, b)
        payload = json.loads(a)
        self.assertRegex(payload['content_sha256'], r'^[0-9a-f]{64}$')
        self.assertTrue(payload['deterministic'])
        self.assertNotIn('"ms"', a)
        self.assertNotIn('elapsed_ms', a)

    def test_plain_json_also_carries_fingerprint(self):
        payload = json.loads(self._cli('--json'))
        canon = json.loads(self._cli('--json', '--canonical'))
        self.assertEqual(payload['content_sha256'], canon['content_sha256'])
        self.assertIn('ms', payload['trace'][0])

    def test_canonical_text_matches_function(self):
        out = self._cli('--canonical')
        ctx = fscr.run_pipeline(self.img, vf=NO_OCR_VF)
        self.assertEqual(out.rstrip('\n'), fscr.format_pipeline_report(ctx, canonical=True))


class CanonicalMcpTests(_SyntheticImage):
    def test_canonical_run_has_no_cache_flag_and_is_stable(self):
        import flowsight_mcp as fmcp

        first = fmcp.flowsight_screen_run(str(self.img), vf=NO_OCR_VF, canonical=True)
        second = fmcp.flowsight_screen_run(str(self.img), vf=NO_OCR_VF, canonical=True)  # cache HIT
        self.assertEqual(first, second)
        self.assertNotIn('cache=', first)
        self.assertIn('FINGERPRINT: content_sha256=', first)

    def test_default_run_keeps_cache_flag(self):
        import flowsight_mcp as fmcp

        out = fmcp.flowsight_screen_run(str(self.img), vf=NO_OCR_VF)
        self.assertIn('[cache=', out)

    def test_canonical_query_has_no_cache_flag(self):
        import flowsight_mcp as fmcp

        out = fmcp.flowsight_screen_query(str(self.img), 'layout', vf='theme,layout', canonical=True)
        self.assertNotIn('cache=', out)


class ZigDetailTests(unittest.TestCase):
    def test_zig_detail_has_no_timing(self):
        fake = {'items': [{'text': 'Hola', 'bbox': [0, 0, 20, 10], 'confidence': 88.0}], 'ocr_ms': 4.2}
        rgb = Image.new('RGB', (40, 20)).tobytes()
        import numpy as np

        arr = np.frombuffer(rgb, dtype=np.uint8).reshape(20, 40, 3)
        with mock.patch.object(focr, 'detect_zig_ocr_engine', return_value=('/bin/z', '/a.fsoa', 'z/0.1')), \
                mock.patch.object(focr._ZIG_OCR_SERVER, 'query', return_value=fake):
            res = focr._run_zig_ocr(arr, 0, 0, 'f', 'eng', 60.0)
        self.assertNotIn('ms', res['detail'])
        self.assertEqual(res['zig_ocr_ms'], 4.2)


@unittest.skipUnless(SHOTS.is_dir(), 'evidence screenshots not present')
class CrossProcessTests(unittest.TestCase):
    """Separate interpreters with different hash seeds must print the same bytes."""

    def _run(self, shot: Path, seed: str) -> str:
        env = dict(os.environ, PYTHONHASHSEED=seed)
        proc = subprocess.run(
            [sys.executable, str(ROOT / 'flowsight_screen.py'), '-i', str(shot), '-vf', NO_OCR_VF, '--canonical'],
            capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout

    def test_canonical_report_identical_across_hash_seeds(self):
        for shot in sorted(SHOTS.glob('shot_0[136]_*.png')):
            with self.subTest(shot=shot.name):
                self.assertEqual(self._run(shot, '1'), self._run(shot, '2'))


if __name__ == '__main__':
    unittest.main()
