"""OCR provenance: every OCR result says which engine, version and atlas read the text.

The zig engine is mocked (fake binary + fake FSOA atlas on disk, patched worker),
so these tests do not need a built OCR engine.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_ocr as focr
import flowsight_screen as fscr
from test_vision_complement import _mk_ctx

FAKE_ZIG = {'items': [{'text': 'Guardar', 'bbox': [2, 2, 40, 14], 'confidence': 90.0}], 'ocr_ms': 1.5}


def _write_atlas(path: Path, count: int, salt: bytes = b'') -> None:
    path.write_bytes(struct.pack('<4sHHHHI', b'FSOA', 3, 12, 16, 0, count) + salt)


class _ZigFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.bin = d / 'flowsight-ocr-zig'
        self.bin.write_bytes(b'\x7fELF fake binary')
        self.atlas = d / 'atlas.fsoa'
        _write_atlas(self.atlas, 6530)
        self.rgb = np.zeros((20, 60, 3), dtype=np.uint8)
        focr._ocr_cache.clear()
        patches = [
            mock.patch.object(focr, 'detect_zig_ocr_engine',
                              return_value=(str(self.bin), str(self.atlas), 'flowsight-ocr-zig/0.1')),
            mock.patch.object(focr._ZIG_OCR_SERVER, 'query', return_value=dict(FAKE_ZIG)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        focr._ocr_cache.clear()
        self.tmp.cleanup()

    def _run(self, **kw):
        return focr.run_ocr(self.rgb, 0, 0, 'f', backend='zig', **kw)


class FileHashTests(unittest.TestCase):
    def test_matches_hashlib_and_follows_changes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'x.bin'
            p.write_bytes(b'one')
            self.assertEqual(focr.file_sha256(str(p)), hashlib.sha256(b'one').hexdigest())
            p.write_bytes(b'two!')
            os.utime(p, ns=(time.time_ns(), time.time_ns() + 1_000_000))
            self.assertEqual(focr.file_sha256(str(p)), hashlib.sha256(b'two!').hexdigest())

    def test_missing_file_is_none(self):
        self.assertIsNone(focr.file_sha256('/nonexistent/flowsight/atlas.fsoa'))
        self.assertIsNone(focr.file_sha256(None))

    def test_atlas_template_count(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'a.fsoa'
            _write_atlas(p, 42)
            self.assertEqual(focr.atlas_template_count(str(p)), 42)
            p.write_bytes(b'NOPE' + b'\x00' * 12)
            self.assertIsNone(focr.atlas_template_count(str(p)))


class ZigProvenanceTests(_ZigFixture):
    def test_records_engine_binary_and_atlas(self):
        prov = self._run()['provenance']
        self.assertEqual(prov['backend_requested'], 'zig')
        self.assertEqual(prov['backend_used'], 'zig')
        self.assertEqual(prov['engine'], 'flowsight-ocr-zig/0.1')
        self.assertEqual(prov['atlas_sha256'], hashlib.sha256(self.atlas.read_bytes()).hexdigest())
        self.assertEqual(prov['binary_sha256'], hashlib.sha256(self.bin.read_bytes()).hexdigest())
        self.assertEqual(prov['atlas_templates'], 6530)
        self.assertEqual(prov['preprocessing'], 'serve_rgb_bt601')

    def test_same_atlas_hits_cache(self):
        self.assertEqual(self._run()['cache'], 'MISS')
        again = self._run()
        self.assertEqual(again['cache'], 'HIT')
        self.assertIn('provenance', again)

    def test_rebuilt_atlas_invalidates_cache(self):
        first = self._run()
        _write_atlas(self.atlas, 7000, salt=b'rebuilt')
        os.utime(self.atlas, ns=(time.time_ns(), time.time_ns() + 1_000_000))
        second = self._run()
        self.assertEqual(second['cache'], 'MISS')
        self.assertNotEqual(first['provenance']['atlas_sha256'], second['provenance']['atlas_sha256'])
        self.assertEqual(second['provenance']['atlas_templates'], 7000)


class BackendResolutionTests(unittest.TestCase):
    def test_resolve_backend(self):
        self.assertEqual(focr._resolve_backend('zig', True), 'zig')
        self.assertEqual(focr._resolve_backend('auto', True), 'tesseract')
        self.assertEqual(focr._resolve_backend('auto', False), 'rapidocr')
        self.assertEqual(focr._resolve_backend('rapidocr', True), 'rapidocr')
        self.assertEqual(focr._resolve_backend('tesseract', False), 'tesseract')

    def test_absent_engine_reports_none(self):
        rgb = np.zeros((10, 10, 3), dtype=np.uint8)
        with mock.patch.object(focr, 'detect_rapidocr_engine', return_value=(False, 'absent')):
            res = focr.run_ocr(rgb, 0, 0, 'f', backend='rapidocr')
        self.assertEqual(res['status'], focr.OCR_ABSENT)
        self.assertEqual(res['provenance']['backend_requested'], 'rapidocr')
        self.assertEqual(res['provenance']['backend_used'], 'none')

    def test_auto_records_what_ran(self):
        rgb = np.zeros((10, 10, 3), dtype=np.uint8)
        with mock.patch.object(focr, 'detect_tesseract_engine', return_value=(None, 'absent')), \
                mock.patch.object(focr, 'detect_rapidocr_engine', return_value=(False, 'absent')):
            res = focr.run_ocr(rgb, 0, 0, 'f', backend='auto')
        self.assertEqual(res['provenance']['backend_requested'], 'auto')

    def test_provider_is_labelled(self):
        rgb = np.zeros((10, 10, 3), dtype=np.uint8)

        def prov(rgb, offset_x=0, offset_y=0, source_frame='', lang='eng'):
            return {'status': focr.OCR_EMPTY, 'engine': 'fake', 'items': []}

        res = focr.run_ocr(rgb, 0, 0, 'f', provider=prov)
        self.assertEqual(res['provenance']['backend_used'], 'provider')
        self.assertEqual(res['provenance']['engine'], 'fake')


class ReportAndFingerprintTests(unittest.TestCase):
    def _ctx(self, atlas_sha: str):
        ctx = _mk_ctx(ocr_items=[])
        ctx.artifacts['ocr'].update({
            'engine': 'flowsight-ocr-zig/0.1', 'lang': 'eng', 'confidence_scale': 'zig', 'detail': 'x',
            'provenance': {
                'backend_requested': 'auto', 'backend_used': 'zig', 'engine': 'flowsight-ocr-zig/0.1',
                'atlas_sha256': atlas_sha, 'binary_sha256': 'b' * 64, 'atlas_templates': 6530,
                'preprocessing': 'serve_rgb_bt601',
            },
        })
        ctx.trace.append({'filter': 'ocr', 'params': {}, 'ms': 1.0})
        return ctx

    def test_report_shows_provenance_line(self):
        rep = fscr.format_pipeline_report(self._ctx('a' * 64), canonical=True)
        line = next(ln for ln in rep.splitlines() if ln.startswith('  provenance:'))
        self.assertIn('backend=zig (requested auto)', line)
        self.assertIn('atlas_sha256=aaaaaaaaaaaa', line)
        self.assertIn('atlas_templates=6530', line)

    def test_fingerprint_ignores_provenance(self):
        a, b = self._ctx('a' * 64), self._ctx('c' * 64)
        self.assertEqual(fscr.content_fingerprint(a), fscr.content_fingerprint(b))
        self.assertNotEqual(
            fscr.format_pipeline_report(a, canonical=True),
            fscr.format_pipeline_report(b, canonical=True),
        )


if __name__ == '__main__':
    unittest.main()
