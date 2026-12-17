"""Search results come back in one fixed order, whatever SQLite's row order is.

Order: score desc, matched terms desc, mtime newest first, then path and frame_id.
OCR is mocked so the suite does not need an OCR engine.
"""
from __future__ import annotations

import itertools
import os
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_index as fidx
import flowsight_ocr as focr


def _cand(path, score, terms, mtime, fid):
    return {'path': path, 'score': score, 'matched_terms': terms, 'mtime_utc': mtime, 'frame_id': fid}


class RankCandidatesTests(unittest.TestCase):
    CANDS = [
        _cand('/s/a.png', 0.70, ['ufw'], '2026-12-01T10:00:00Z', 1),
        _cand('/s/b.png', 0.70, ['ufw'], '2026-12-03T10:00:00Z', 2),
        _cand('/s/c.png', 0.90, ['ufw', '3128'], '2026-11-01T10:00:00Z', 3),
        _cand('/s/d.png', 0.70, ['ufw'], '2026-12-03T10:00:00Z', 4),
        _cand('/s/e.png', 0.70, ['ufw', '3128'], '2026-10-01T10:00:00Z', 5),
    ]
    EXPECTED = ['/s/c.png', '/s/e.png', '/s/b.png', '/s/d.png', '/s/a.png']

    def test_documented_order(self):
        out = fidx.rank_candidates([dict(c) for c in self.CANDS])
        self.assertEqual([c['path'] for c in out], self.EXPECTED)

    def test_order_does_not_depend_on_input_order(self):
        for perm in itertools.permutations(self.CANDS):
            out = fidx.rank_candidates([dict(c) for c in perm])
            self.assertEqual([c['path'] for c in out], self.EXPECTED)

    def test_newest_first_on_equal_score(self):
        out = fidx.rank_candidates([dict(self.CANDS[0]), dict(self.CANDS[1])])
        self.assertEqual(out[0]['mtime_utc'], '2026-12-03T10:00:00Z')


def _fake_ocr(rgb, offset_x=0, offset_y=0, source_frame='', lang='eng', **_kw):
    return {
        'status': focr.OCR_OBSERVED, 'engine': 'fake-ocr/1', 'confidence_scale': 'fake',
        'source_frame': source_frame, 'lang': lang, 'preprocessing': 'none', 'detail': 'fake',
        'items': [{
            'id': 'O0', 'text': 'deploy ok', 'bbox': [offset_x + 10, offset_y + 10, offset_x + 90, offset_y + 24],
            'confidence': 95.0, 'min_word_confidence': 95.0, 'confidence_scale': 'fake',
            'engine': 'fake-ocr/1', 'source_frame': source_frame, 'status': focr.OCR_OBSERVED,
        }],
    }


class SearchOrderIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.shots = []
        for i, name in enumerate(['zeta.png', 'alpha.png', 'mid.png']):
            p = self.dir / name
            im = Image.new('RGB', (320, 200), (30, 30, 40))
            ImageDraw.Draw(im).rectangle((20 + i * 5, 60, 120 + i * 5, 100), fill=(60, 120, 220))
            im.save(p, format='PNG')
            self.shots.append(p)
        same = 1_700_000_000
        for p in self.shots:
            os.utime(p, (same, same))  # identical mtime: only the path can break the tie

    def tearDown(self):
        self.tmp.cleanup()

    def _search(self, order, db_name):
        db = self.dir / db_name
        for p in order:  # index one by one so frame_id / rowid follow this order
            fidx.index_paths([p], use_ocr=True, db_path=db, ocr_provider=_fake_ocr)
        res = fidx.search_index('deploy', db_path=db, limit=10)
        return [Path(c['path']).name for c in res['candidates']]

    def test_same_order_whatever_the_indexing_order(self):
        a = self._search(self.shots, 'a.sqlite')
        b = self._search(list(reversed(self.shots)), 'b.sqlite')
        self.assertEqual(a, b)
        self.assertEqual(a, ['alpha.png', 'mid.png', 'zeta.png'])

    def test_newer_file_ranks_first_on_tie(self):
        newer = self.shots[0]  # zeta.png
        os.utime(newer, (1_800_000_000, 1_800_000_000))
        names = self._search(self.shots, 'c.sqlite')
        self.assertEqual(names[0], 'zeta.png')


if __name__ == '__main__':
    unittest.main()
