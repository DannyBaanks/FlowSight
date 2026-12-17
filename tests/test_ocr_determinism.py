"""Real OCR engines give byte-identical canonical output run after run.

Each available backend (zig, rapidocr, tesseract) reads the same screenshots in
fresh processes with different PYTHONHASHSEED values, pinned to one CPU core
with taskset when it exists, and (for zig) through the persistent --serve worker
and the one-shot --pgm path. Backends that aren't installed are skipped.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import flowsight_ocr as focr

SHOTS = [
    ROOT / 'evidence' / 'm5' / 'seven_shots' / 'shot_01_browser_docs.png',
    ROOT / 'evidence' / 'm5' / 'seven_shots' / 'shot_03_ufw_terminal.png',
]


def _available(backend: str) -> bool:
    if backend == 'zig':
        return bool(focr.detect_zig_ocr_engine()[0])
    if backend == 'rapidocr':
        return bool(focr.detect_rapidocr_engine()[0])
    if backend == 'tesseract':
        return bool(focr.detect_tesseract_engine()[0])
    return False


def _run(shot: Path, backend: str, *, seed: str, pin_cpu: bool = False, extra_env: dict | None = None) -> dict:
    cmd = [sys.executable, str(ROOT / 'flowsight_screen.py'), '-i', str(shot),
           '--one-shot', '--ocr-backend', backend, '--canonical', '--json']
    if pin_cpu:
        cmd = ['taskset', '-c', '0', *cmd]
    env = dict(os.environ, PYTHONHASHSEED=seed)
    env.update(extra_env or {})
    out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
    if out.returncode != 0:
        raise AssertionError(f'{" ".join(cmd)} failed:\n{out.stderr[-2000:]}')
    return json.loads(out.stdout)


def _ocr_core(payload: dict) -> list[tuple]:
    items = payload['artifacts']['ocr'].get('items', [])
    return [(it['text'], tuple(it['bbox']), it.get('confidence')) for it in items]


class _EngineDeterminism:
    backend = ''

    def setUp(self):
        if not _available(self.backend):
            self.skipTest(f'{self.backend} OCR not installed')

    def test_repeat_runs_are_identical(self):
        for shot in SHOTS:
            with self.subTest(shot=shot.name):
                first = _run(shot, self.backend, seed='1')
                self.assertEqual(first['artifacts']['ocr']['provenance']['backend_used'], self.backend)
                self.assertTrue(first['deterministic'])
                self.assertTrue(_ocr_core(first), 'expected some OCR text on this shot')
                for seed in ('2', '3'):
                    again = _run(shot, self.backend, seed=seed)
                    self.assertEqual(again, first, f'seed {seed} changed the canonical output')

    def test_single_core_matches_all_cores(self):
        if not shutil.which('taskset'):
            self.skipTest('taskset not available')
        shot = SHOTS[1]
        self.assertEqual(_run(shot, self.backend, seed='1', pin_cpu=True), _run(shot, self.backend, seed='1'))


class ZigDeterminismTests(_EngineDeterminism, unittest.TestCase):
    backend = 'zig'

    def test_serve_worker_matches_one_shot_pgm(self):
        for shot in SHOTS:
            with self.subTest(shot=shot.name):
                served = _run(shot, 'zig', seed='1')
                pgm = _run(shot, 'zig', seed='1', extra_env={'FLOWSIGHT_ZIG_OCR_NO_SERVE': '1'})
                self.assertEqual(_ocr_core(served), _ocr_core(pgm))


class RapidOCRDeterminismTests(_EngineDeterminism, unittest.TestCase):
    backend = 'rapidocr'


class TesseractDeterminismTests(_EngineDeterminism, unittest.TestCase):
    backend = 'tesseract'


if __name__ == '__main__':
    unittest.main()
