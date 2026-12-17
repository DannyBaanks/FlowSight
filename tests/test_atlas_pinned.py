"""The Zig OCR atlas is committed, built from pinned fonts, and checked against its manifest.

The cheap checks (atlas and font hashes vs the manifest) always run. The full
rebuild runs only when this machine's Pillow/FreeType/numpy match the manifest
(it takes a while; set FLOWSIGHT_SKIP_ATLAS_REBUILD=1 to skip it).
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ZIG = ROOT / 'zig_ocr'
ATLAS = ZIG / 'atlas.fsoa'
MANIFEST = ZIG / 'atlas.manifest.json'

sys.path.insert(0, str(ROOT))
import flowsight_ocr as focr


def _load_build_atlas():
    spec = importlib.util.spec_from_file_location('fs_build_atlas', ZIG / 'build_atlas.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ba = _load_build_atlas()


class CommittedAtlasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))

    def test_atlas_matches_manifest(self):
        self.assertEqual(ba.sha256_file(ATLAS), self.manifest['atlas_sha256'])
        self.assertEqual(ATLAS.stat().st_size, self.manifest['atlas_bytes'])
        with open(ATLAS, 'rb') as f:
            magic, version, gw, gh, _res, count = struct.unpack('<4sHHHHI', f.read(16))
        self.assertEqual((magic, version), (b'FSOA', 3))
        self.assertEqual([gw, gh], self.manifest['grid'])
        self.assertEqual(count, self.manifest['templates'])

    def test_manifest_describes_the_pinned_build(self):
        m = self.manifest
        self.assertEqual(m['font_source'], 'pinned')
        self.assertEqual([e['file'] for e in m['fonts']], ba.PINNED_FONTS)
        self.assertEqual(m['font_sizes'], ba.FONT_SIZES)
        self.assertEqual(set(m['build_env']), {'pillow', 'freetype', 'numpy'})

    def test_pinned_fonts_are_in_repo_and_unchanged(self):
        for entry in self.manifest['fonts']:
            fp = ba.FONTS_DIR / entry['file']
            self.assertTrue(fp.is_file(), entry['file'])
            self.assertEqual(ba.sha256_file(fp), entry['sha256'], entry['file'])

    def test_font_licenses_ship_with_fonts(self):
        lic = ba.FONTS_DIR / 'LICENSES'
        names = sorted(p.name for p in lic.iterdir())
        self.assertEqual(names, [
            'fonts-dejavu-core.copyright', 'fonts-liberation.copyright',
            'fonts-noto-core.copyright', 'fonts-ubuntu.copyright',
        ])

    def test_atlas_is_tracked_not_ignored(self):
        self.assertNotIn('atlas.fsoa', (ZIG / '.gitignore').read_text(encoding='utf-8').split())

    def test_default_engine_points_at_committed_atlas(self):
        if os.environ.get('FLOWSIGHT_ZIG_OCR_ATLAS'):
            self.skipTest('FLOWSIGHT_ZIG_OCR_ATLAS overrides the atlas path')
        bin_path, atlas_path, _ver = focr.detect_zig_ocr_engine()
        if not bin_path:
            self.skipTest('flowsight-ocr-zig binary not built')
        self.assertEqual(Path(atlas_path).resolve(), ATLAS.resolve())


class CheckModeTests(unittest.TestCase):
    def _copy(self, td, mutate):
        atlas = Path(td) / 'atlas.fsoa'
        shutil.copyfile(ATLAS, atlas)
        m = json.loads(MANIFEST.read_text(encoding='utf-8'))
        mutate(m)
        ba.manifest_path_for(atlas).write_text(json.dumps(m), encoding='utf-8')
        return atlas

    def test_tampered_atlas_hash_fails(self):
        with tempfile.TemporaryDirectory() as td:
            atlas = self._copy(td, lambda m: m.update(atlas_sha256='0' * 64))
            self.assertEqual(ba.check_atlas(atlas), 1)

    def test_changed_font_hash_fails(self):
        def bump(m):
            m['fonts'][0]['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(ba.check_atlas(self._copy(td, bump)), 1)

    def test_different_build_env_is_reported_not_rebuilt(self):
        def other_env(m):
            m['build_env']['pillow'] = '0.0.0'
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(ba.check_atlas(self._copy(td, other_env)), 3)

    def test_pip_pins_come_from_manifest(self):
        m = json.loads(MANIFEST.read_text(encoding='utf-8'))
        pins = ba.pip_pins(m)
        self.assertEqual(pins, f"Pillow=={m['build_env']['pillow']} numpy=={m['build_env']['numpy']}")


class RebuildTests(unittest.TestCase):
    def test_rebuild_reproduces_committed_atlas(self):
        if os.environ.get('FLOWSIGHT_SKIP_ATLAS_REBUILD'):
            self.skipTest('FLOWSIGHT_SKIP_ATLAS_REBUILD set')
        m = json.loads(MANIFEST.read_text(encoding='utf-8'))
        if m['build_env'] != ba.build_env():
            self.skipTest(f"build env {ba.build_env()} differs from manifest {m['build_env']}")
        with tempfile.TemporaryDirectory() as td:
            rebuilt = ba.build_atlas(Path(td) / 'atlas.fsoa', quiet=True)
        self.assertEqual(rebuilt['atlas_sha256'], m['atlas_sha256'])
        self.assertEqual(rebuilt['templates'], m['templates'])


if __name__ == '__main__':
    unittest.main()
