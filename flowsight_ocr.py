"""FlowSight M4-A — Real OCR extraction (Tesseract) & geometric text-control association.

Epistemic guarantees:
  - Uses local `tesseract` binary when available; NEVER invents labels or fakes OCR.
  - When `tesseract` is missing, returns explicit `status="OCR_ABSENT"` with cause.
  - Distinguishes `OCR_OBSERVED`, `OCR_UNCERTAIN`, `OCR_ABSENT`, and `OCR_ERROR`.
  - Explicitly documents confidence scale (`tesseract_0_100_uncalibrated`) and states
    that OCR confidence is NOT a calibrated probability of correctness.
  - An empty OCR output is NOT proof that no text exists on screen.
  - Geometric text-control association distinguishes `TEXT_INSIDE`, `LABEL_ASSOCIATED`,
    `AMBIGUOUS_ASSOCIATION`, and `NO_TEXT_EVIDENCE` without picking arbitrarily on ties.
"""
from __future__ import annotations

import atexit
import copy
import hashlib
import json
import math
import os
import re
import select
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from typing import Any, Callable

import numpy as np
from PIL import Image

OCR_OBSERVED = 'OCR_OBSERVED'
OCR_UNCERTAIN = 'OCR_UNCERTAIN'
OCR_ABSENT = 'OCR_ABSENT'
OCR_ERROR = 'OCR_ERROR'
OCR_EMPTY = 'OCR_EMPTY'  # Empty result (zero items) - does NOT prove absence of text

ASSOC_INSIDE = 'TEXT_INSIDE'
ASSOC_LABEL = 'LABEL_ASSOCIATED'
ASSOC_AMBIGUOUS = 'AMBIGUOUS_ASSOCIATION'
ASSOC_NONE = 'NO_TEXT_EVIDENCE'

DEFAULT_MIN_OBSERVED_CONF = 60.0
TESSERACT_CONF_SCALE = 'tesseract_0_100_uncalibrated (NOT calibrated probability)'
RAPIDOCR_CONF_SCALE = 'rapidocr_0_100_uncalibrated (raw 0..1 x100; NOT calibrated probability)'
ZIG_CONF_SCALE = 'zig_shape_0_100_uncalibrated (SIMD cosine - geometry penalties x100; NOT calibrated probability)'

# Environment variable for opt-in multilingual recognition model
FLOWSIGHT_OCR_REC_MODEL_ENV = 'FLOWSIGHT_OCR_REC_MODEL'

# ============================================================================
# OCR result cache (in-process LRU)
# Key: (image_sha256, crop_bbox, backend, params_hash)
# Bounded to 32 entries
# ============================================================================

_OCR_CACHE_MAX = 32
_ocr_cache: OrderedDict[tuple, tuple[dict, str]] = OrderedDict()  # key -> (result, cache_status)
_ocr_cache_lock = threading.Lock()


def _image_sha256(rgb: np.ndarray) -> str:
    """Compute SHA256 of image bytes."""
    return hashlib.sha256(rgb.tobytes()).hexdigest()


def _ocr_cache_key(
    rgb: np.ndarray,
    offset_x: int,
    offset_y: int,
    backend: str,
    lang: str,
    min_observed_conf: float,
    psm: int,
    rec_model: str | None = None,
) -> tuple:
    """Generate cache key for OCR result."""
    img_hash = _image_sha256(rgb)
    crop_bbox = (offset_x, offset_y, offset_x + rgb.shape[1], offset_y + rgb.shape[0])
    # Engine identity (zig binary + atlas hashes) keeps a rebuilt atlas from serving stale results.
    params = (backend, lang, min_observed_conf, psm, rec_model or '', _engine_identity(backend))
    return (img_hash, crop_bbox, params)


def _get_cached_ocr(
    rgb: np.ndarray,
    offset_x: int,
    offset_y: int,
    backend: str,
    lang: str,
    min_observed_conf: float,
    psm: int,
    rec_model: str | None = None,
) -> tuple[dict | None, str]:
    """Get cached OCR result. Returns (result, cache_status) where cache_status is 'HIT' or 'MISS'."""
    key = _ocr_cache_key(rgb, offset_x, offset_y, backend, lang, min_observed_conf, psm, rec_model)

    with _ocr_cache_lock:
        if key in _ocr_cache:
            result, _ = _ocr_cache[key]
            _ocr_cache.move_to_end(key)
            res_copy = copy.deepcopy(result)
            res_copy['cache'] = 'HIT'
            return res_copy, 'HIT'
        return None, 'MISS'


def _set_cached_ocr(
    rgb: np.ndarray,
    offset_x: int,
    offset_y: int,
    backend: str,
    lang: str,
    min_observed_conf: float,
    psm: int,
    result: dict,
    rec_model: str | None = None,
) -> None:
    """Store OCR result in LRU cache."""
    key = _ocr_cache_key(rgb, offset_x, offset_y, backend, lang, min_observed_conf, psm, rec_model)

    with _ocr_cache_lock:
        _ocr_cache[key] = (copy.deepcopy(result), 'HIT')
        _ocr_cache.move_to_end(key)
        while len(_ocr_cache) > _OCR_CACHE_MAX:
            _ocr_cache.popitem(last=False)


def _invalidate_ocr_cache_for_image(rgb: np.ndarray) -> None:
    """Invalidate all cache entries for a given image."""
    img_hash = _image_sha256(rgb)
    with _ocr_cache_lock:
        keys_to_remove = [k for k in _ocr_cache.keys() if k[0] == img_hash]
        for k in keys_to_remove:
            del _ocr_cache[k]


# ============================================================================
# Column-aware reading order for OCR items
# ============================================================================

def _detect_vertical_gutters(items: list[dict], image_width: int, min_gutter_width: int = 20) -> list[tuple[int, int]]:
    """Detect vertical gutters (x ranges with no text boxes where both sides span vertically).
    Returns list of (x_start, x_end) for each gutter.
    """
    if len(items) < 4:
        return []

    min_y = min(it['bbox'][1] for it in items)
    max_y = max(it['bbox'][3] for it in items)
    total_y_span = max(1, max_y - min_y)

    # Collect all x-ranges covered by text boxes
    x_coverage = [0] * (image_width + 1)
    for it in items:
        x0, x1 = it['bbox'][0], it['bbox'][2]
        x0 = max(0, min(x0, image_width))
        x1 = max(0, min(x1, image_width))
        for x in range(x0, x1):
            x_coverage[x] += 1

    # Find columns (contiguous x ranges with coverage > 0)
    raw_columns = []
    in_column = False
    col_start = 0
    for x in range(image_width + 1):
        if x_coverage[x] > 0 and not in_column:
            in_column = True
            col_start = x
        elif x_coverage[x] == 0 and in_column:
            in_column = False
            raw_columns.append((col_start, x - 1))
    if in_column:
        raw_columns.append((col_start, image_width))

    # Merge adjacent columns unless both sides have at least 2 distinct vertical rows
    # or span at least 45% of total vertical text span (prevents splitting a single row of horizontal buttons)
    def _col_is_vertical_pane(x0: int, x1: int) -> bool:
        c_items = [it for it in items if x0 <= (it['bbox'][0] + it['bbox'][2]) // 2 <= x1]
        if len(c_items) < 2:
            return False
        y_bands = {it['bbox'][1] // 15 for it in c_items}
        c_span = max(it['bbox'][3] for it in c_items) - min(it['bbox'][1] for it in c_items)
        return len(y_bands) >= 2 and (c_span >= total_y_span * 0.40 or len(y_bands) >= 3)

    gutters = []
    for i in range(len(raw_columns) - 1):
        gap_start = raw_columns[i][1] + 1
        gap_end = raw_columns[i + 1][0] - 1
        if gap_end - gap_start + 1 >= min_gutter_width:
            left_x0 = 0 if not gutters else gutters[-1][1] + 1
            left_x1 = gap_start - 1
            right_x0 = gap_end + 1
            right_x1 = image_width
            if _col_is_vertical_pane(left_x0, left_x1) and _col_is_vertical_pane(right_x0, right_x1):
                gutters.append((gap_start, gap_end))

    return gutters


def _order_items_column_aware(items: list[dict]) -> list[dict]:
    """Order OCR items column by column, top to bottom.
    Detects vertical gutters and groups items by column.
    Falls back to (y//10, x) ordering if no clear gutters.
    Assigns sequential IDs O0..On in reading order.
    """
    if not items:
        return items

    # Estimate image width from max bbox x1
    image_width = max(it['bbox'][2] for it in items)

    # Detect gutters
    gutters = _detect_vertical_gutters(items, image_width)

    if not gutters:
        # No clear gutters - fall back to original ordering
        ordered = sorted(items, key=lambda r: (r['bbox'][1] // 10, r['bbox'][0]))
        for idx, it in enumerate(ordered):
            it['id'] = f'O{idx}'
        return ordered

    # Assign each item to a column based on its center x
    columns = []
    prev_end = -1
    for gutter_start, gutter_end in gutters:
        col_x0 = prev_end + 1
        col_x1 = gutter_start - 1
        if col_x1 >= col_x0:
            columns.append((col_x0, col_x1))
        prev_end = gutter_end
    # Last column
    if prev_end < image_width:
        columns.append((prev_end + 1, image_width))

    # If only one column, fall back
    if len(columns) <= 1:
        ordered = sorted(items, key=lambda r: (r['bbox'][1] // 10, r['bbox'][0]))
        for idx, it in enumerate(ordered):
            it['id'] = f'O{idx}'
        return ordered

    # Group items by column
    column_items: dict[int, list[dict]] = {i: [] for i in range(len(columns))}
    for it in items:
        cx = (it['bbox'][0] + it['bbox'][2]) // 2
        col_idx = 0
        for i, (col_x0, col_x1) in enumerate(columns):
            if col_x0 <= cx <= col_x1:
                col_idx = i
                break
        column_items[col_idx].append(it)

    # Sort each column by y, then concatenate
    ordered = []
    for i in range(len(columns)):
        col_items = column_items[i]
        col_items.sort(key=lambda r: (r['bbox'][1] // 10, r['bbox'][0]))
        ordered.extend(col_items)

    for idx, it in enumerate(ordered):
        it['id'] = f'O{idx}'
    return ordered


_RAPIDOCR_SINGLETON: dict[str, Any] = {}


def detect_rapidocr_engine() -> tuple[bool, str]:
    """Return (available, version_string) for local rapidocr-onnxruntime."""
    try:
        import rapidocr_onnxruntime as rmod
        ver = getattr(rmod, '__version__', 'installed')
        return True, f'rapidocr-onnxruntime {ver} (PP-OCRv4 ONNX)'
    except ImportError:
        return False, 'absent'


def _get_rapidocr_instance(rec_model_path: str | None = None):
    global _RAPIDOCR_SINGLETON
    eff_rec = rec_model_path or os.environ.get(FLOWSIGHT_OCR_REC_MODEL_ENV) or ''
    if eff_rec not in _RAPIDOCR_SINGLETON:
        from rapidocr_onnxruntime import RapidOCR
        if eff_rec:
            _RAPIDOCR_SINGLETON[eff_rec] = RapidOCR(rec_model_path=eff_rec)
        else:
            _RAPIDOCR_SINGLETON[eff_rec] = RapidOCR()
    return _RAPIDOCR_SINGLETON[eff_rec]


def _run_rapidocr(
    rgb: np.ndarray,
    offset_x: int,
    offset_y: int,
    source_frame: str,
    lang: str,
    min_observed_conf: float,
    rec_model_path: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    avail, engine_ver = detect_rapidocr_engine()
    if not avail:
        return {
            'status': OCR_ABSENT,
            'engine': 'none',
            'confidence_scale': RAPIDOCR_CONF_SCALE,
            'source_frame': source_frame,
            'lang': lang,
            'preprocessing': 'none',
            'detail': 'rapidocr-onnxruntime not installed',
            'note': 'OCR_ABSENT means text could not be read; it does NOT prove the screen has no text.',
            'items': [],
            'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        }
    try:
        engine = _get_rapidocr_instance(rec_model_path=rec_model_path)
        # RapidOCR expects BGR or RGB numpy array (PIL/RGB works cleanly; pass BGR for cv2 native consistency)
        bgr = rgb[:, :, ::-1].copy()
        result, _elapse = engine(bgr)
    except Exception as e:
        return {
            'status': OCR_ERROR,
            'engine': engine_ver,
            'confidence_scale': RAPIDOCR_CONF_SCALE,
            'source_frame': source_frame,
            'lang': lang,
            'preprocessing': 'native_bgr',
            'detail': f'rapidocr execution failed: {e}',
            'items': [],
            'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        }

    items: list[dict[str, Any]] = []
    for entry in (result or []):
        # entry = [quad_points, text, score_0_to_1]
        if not entry or len(entry) < 3:
            continue
        pts, raw_txt, raw_score = entry[0], str(entry[1]).strip(), float(entry[2])
        if not raw_txt:
            continue
        xs = [int(round(p[0])) for p in pts]
        ys = [int(round(p[1])) for p in pts]
        x0, x1 = max(0, min(xs)), max(xs)
        y0, y1 = max(0, min(ys)), max(ys)
        if x1 <= x0 or y1 <= y0:
            continue
        conf = round(max(0.0, min(100.0, raw_score * 100.0)), 1)
        st = OCR_OBSERVED if conf >= min_observed_conf else OCR_UNCERTAIN
        items.append({
            'text': raw_txt,
            'bbox': [offset_x + x0, offset_y + y0, offset_x + x1, offset_y + y1],
            'confidence': conf,
            'min_word_confidence': conf,
            'confidence_scale': RAPIDOCR_CONF_SCALE,
            'engine': engine_ver,
            'source_frame': source_frame,
            'status': st,
        })

    # Column-aware ordering
    items = _order_items_column_aware(items)

    for idx, it in enumerate(items):
        it['id'] = f'O{idx}'

    # Determine overall status: OCR_EMPTY if zero items, else based on item statuses
    if not items:
        overall = OCR_EMPTY
        detail = '0 line(s) extracted via RapidOCR; empty result does NOT prove absence of text'
    else:
        overall = OCR_OBSERVED if any(it['status'] == OCR_OBSERVED for it in items) else OCR_UNCERTAIN
        detail = f'{len(items)} line(s) extracted via RapidOCR; empty result does NOT prove absence of text'
    return {
        'status': overall,
        'engine': engine_ver,
        'confidence_scale': RAPIDOCR_CONF_SCALE,
        'source_frame': source_frame,
        'lang': lang,
        'preprocessing': 'native_bgr',
        'detail': detail,
        'items': items,
        'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
    }


def normalize_text(text: str) -> str:
    """Normalize OCR/reference text for comparison (lowercase, collapsed whitespace)."""
    return re.sub(r'\s+', ' ', (text or '').strip()).lower()


def levenshtein(seq_a, seq_b) -> int:
    """Exact deterministic Levenshtein edit distance over sequences (str or list[str])."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def compute_cer_wer(reference: str, hypothesis: str) -> dict[str, float]:
    """Compute Character Error Rate (CER) and Word Error Rate (WER) on normalized strings."""
    ref_c = normalize_text(reference)
    hyp_c = normalize_text(hypothesis)
    cer = levenshtein(ref_c, hyp_c) / max(1, len(ref_c)) if ref_c else (0.0 if not hyp_c else 1.0)
    ref_w = ref_c.split()
    hyp_w = hyp_c.split()
    wer = levenshtein(ref_w, hyp_w) / max(1, len(ref_w)) if ref_w else (0.0 if not hyp_w else 1.0)
    return {'cer': round(cer, 4), 'wer': round(wer, 4)}


# ============================================================================
# OCR provenance: which engine, version and atlas produced the text
# ============================================================================

_FILE_SHA_CACHE: dict[tuple[str, int, int], str] = {}
_FILE_SHA_LOCK = threading.Lock()


def file_sha256(path: str | None) -> str | None:
    """sha256 of a file, memoized by (realpath, mtime_ns, size); None if unreadable."""
    if not path:
        return None
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
    except OSError:
        return None
    key = (real, st.st_mtime_ns, st.st_size)
    with _FILE_SHA_LOCK:
        hit = _FILE_SHA_CACHE.get(key)
    if hit is not None:
        return hit
    h = hashlib.sha256()
    try:
        with open(real, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
    except OSError:
        return None
    digest = h.hexdigest()
    with _FILE_SHA_LOCK:
        _FILE_SHA_CACHE[key] = digest
    return digest


def atlas_template_count(atlas_path: str | None) -> int | None:
    """Template count from an FSOA header (magic, version, grid_w, grid_h, reserved, count)."""
    if not atlas_path:
        return None
    try:
        with open(atlas_path, 'rb') as f:
            hdr = f.read(16)
        magic, _ver, _gw, _gh, _res, count = struct.unpack('<4sHHHHI', hdr)
    except (OSError, struct.error):
        return None
    return int(count) if magic == b'FSOA' else None


def _engine_identity(backend: str) -> str:
    """Short identity string for cache keys; only zig has on-disk artifacts that can change in-process."""
    if backend != 'zig':
        return ''
    bin_path, atlas_path, _ver = detect_zig_ocr_engine()
    return f'{file_sha256(bin_path) or "-"}:{file_sha256(atlas_path) or "-"}'


def _onnxruntime_version() -> str | None:
    try:
        from importlib.metadata import version
        return version('onnxruntime')
    except Exception:
        return None


def ocr_provenance(
    backend_requested: str,
    backend_used: str,
    res: dict[str, Any],
    *,
    min_observed_conf: float,
    psm: int,
    rec_model_path: str | None = None,
) -> dict[str, Any]:
    """Record what actually read the text, so two machines' outputs can be compared.

    Kept out of the content fingerprint (flowsight_screen.content_fingerprint), which
    covers results only; it stays in canonical reports and JSON.
    """
    prov: dict[str, Any] = {
        'backend_requested': backend_requested,
        'backend_used': backend_used,
        'engine': res.get('engine'),
        'lang': res.get('lang'),
        'min_observed_conf': min_observed_conf,
        'preprocessing': res.get('preprocessing'),
    }
    if backend_used == 'zig':
        bin_path, atlas_path, _ver = detect_zig_ocr_engine()
        prov['binary_sha256'] = file_sha256(bin_path)
        prov['atlas_sha256'] = file_sha256(atlas_path)
        prov['atlas_templates'] = atlas_template_count(atlas_path)
    elif backend_used == 'rapidocr':
        prov['onnxruntime'] = _onnxruntime_version()
        prov['rec_model'] = os.path.basename(rec_model_path) if rec_model_path else 'default'
        if rec_model_path:
            prov['rec_model_sha256'] = file_sha256(rec_model_path)
    elif backend_used == 'tesseract':
        prov['psm'] = psm
    return prov


def _resolve_backend(bmode: str, tesseract_available: bool) -> str:
    """Map a requested backend ('auto', 'zig', 'rapidocr', 'tesseract') to the one that runs."""
    if bmode == 'zig':
        return 'zig'
    if bmode == 'rapidocr' or (bmode == 'auto' and not tesseract_available):
        return 'rapidocr'
    return 'tesseract'


def detect_tesseract_engine() -> tuple[str | None, str]:
    """Return (binary_path, version_string) or (None, 'absent')."""
    tess = shutil.which('tesseract')
    if not tess:
        return None, 'absent'
    try:
        proc = subprocess.run([tess, '--version'], capture_output=True, text=True, timeout=5)
        first = (proc.stdout or proc.stderr or '').strip().splitlines()
        ver = first[0].strip() if first else 'tesseract (unknown version)'
        return tess, ver
    except (OSError, subprocess.SubprocessError):
        return tess, 'tesseract (version query failed)'


def detect_zig_ocr_engine() -> tuple[str | None, str | None, str]:
    """Locate the local Zig Shape OCR binary and FSOA atlas if built."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    bin_path = os.environ.get('FLOWSIGHT_ZIG_OCR_BIN') or os.path.join(
        base_dir, 'zig_ocr', 'zig-out', 'bin', 'flowsight-ocr-zig'
    )
    atlas_path = os.environ.get('FLOWSIGHT_ZIG_OCR_ATLAS') or os.path.join(
        base_dir, 'zig_ocr', 'atlas.fsoa'
    )
    if os.path.isfile(bin_path) and os.access(bin_path, os.X_OK) and os.path.isfile(atlas_path):
        return bin_path, atlas_path, 'flowsight-ocr-zig/0.1'
    return None, None, 'absent'


class _ZigOcrServer:
    """Thread-safe persistent `flowsight-ocr-zig --serve` worker (zero spawn/atlas reload per frame)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._key: tuple[str, str] | None = None

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._key = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=0.5)
            except OSError:
                pass
        except OSError:
            pass

    def shutdown(self) -> None:
        with self._lock:
            self._stop_locked()

    def _ensure_started_locked(self, bin_path: str, atlas_path: str) -> subprocess.Popen:
        key = (bin_path, atlas_path)
        if self._proc is not None and self._key == key and self._proc.poll() is None:
            return self._proc
        self._stop_locked()
        self._proc = subprocess.Popen(
            [bin_path, '--atlas', atlas_path, '--serve'],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=65536,
        )
        self._key = key
        return self._proc

    def query(
        self,
        bin_path: str,
        atlas_path: str,
        rgb: np.ndarray,
        min_conf: float,
        timeout_s: float,
    ) -> dict[str, Any]:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if arr.ndim == 2:
            h, w = arr.shape
            ch = 1
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            if arr.shape[2] > 3:
                arr = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
            h, w, ch = arr.shape
        else:
            raise ValueError(f'Unsupported image shape for zig OCR: {arr.shape}')

        min_conf_q8 = max(0, min(65535, int(round(min_conf * 256.0))))
        hdr = struct.pack('<4sIIBBH', b'FSQ1', int(w), int(h), int(ch), 0, min_conf_q8)
        mv = memoryview(arr).cast('B')

        with self._lock:
            last_err: Exception | None = None
            for _attempt in range(2):
                proc = self._ensure_started_locked(bin_path, atlas_path)
                assert proc.stdin is not None and proc.stdout is not None
                try:
                    proc.stdin.write(hdr)
                    proc.stdin.write(mv)
                    proc.stdin.flush()

                    ready, _, _ = select.select([proc.stdout], [], [], timeout_s)
                    if not ready:
                        self._stop_locked()
                        raise TimeoutError(f'flowsight-ocr-zig --serve timed out after {timeout_s}s')

                    line = proc.stdout.readline()
                    if not line:
                        self._stop_locked()
                        raise EOFError('flowsight-ocr-zig --serve closed stdout unexpectedly')
                    return json.loads(line.decode('utf-8', errors='replace'))
                except (OSError, EOFError, ValueError) as e:
                    last_err = e
                    self._stop_locked()
                    continue
            assert last_err is not None
            raise last_err


_ZIG_OCR_SERVER = _ZigOcrServer()
atexit.register(_ZIG_OCR_SERVER.shutdown)


def shutdown_zig_ocr_server() -> None:
    """Cleanly stop the persistent Zig OCR worker process (if running)."""
    _ZIG_OCR_SERVER.shutdown()


def _run_zig_ocr(
    rgb: np.ndarray,
    offset_x: int,
    offset_y: int,
    source_frame: str,
    lang: str,
    min_observed_conf: float,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Run local Zig SIMD shape OCR (`flowsight-ocr-zig`) over an RGB array."""
    t0 = time.perf_counter()
    bin_path, atlas_path, engine_ver = detect_zig_ocr_engine()
    if not bin_path or not atlas_path:
        return {
            'status': OCR_ABSENT,
            'engine': 'none',
            'confidence_scale': ZIG_CONF_SCALE,
            'source_frame': source_frame,
            'lang': lang,
            'preprocessing': 'none',
            'detail': 'flowsight-ocr-zig binary or atlas.fsoa absent (build via zig_ocr/)',
            'note': 'OCR_ABSENT means text could not be read; it does NOT prove the screen has no text.',
            'items': [],
            'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        }

    preprocessing = 'serve_rgb_bt601'
    data: dict[str, Any] | None = None
    use_serve = os.environ.get('FLOWSIGHT_ZIG_OCR_NO_SERVE', '').strip() not in ('1', 'true', 'yes')
    if use_serve:
        try:
            data = _ZIG_OCR_SERVER.query(bin_path, atlas_path, rgb, min_observed_conf, timeout_s)
        except Exception:
            data = None

    if data is None:
        preprocessing = 'grayscale_pgm_p5'
        gray = Image.fromarray(rgb, mode='RGB').convert('L')
        h, w = rgb.shape[:2]
        pgm_bytes = f'P5\n{w} {h}\n255\n'.encode('ascii') + gray.tobytes()
        try:
            proc = subprocess.run(
                [bin_path, '--atlas', atlas_path, '--pgm', '-', '--min-conf', str(min_observed_conf)],
                input=pgm_bytes,
                capture_output=True, timeout=timeout_s,
            )
        except (OSError, subprocess.SubprocessError) as e:
            return {
                'status': OCR_ERROR,
                'engine': engine_ver,
                'confidence_scale': ZIG_CONF_SCALE,
                'source_frame': source_frame,
                'lang': lang,
                'preprocessing': preprocessing,
                'detail': f'flowsight-ocr-zig execution failed: {e}',
                'items': [],
                'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
            }

        stdout_txt = proc.stdout.decode('utf-8', errors='replace') if proc.stdout else ''
        stderr_txt = proc.stderr.decode('utf-8', errors='replace') if proc.stderr else ''
        if proc.returncode != 0:
            return {
                'status': OCR_ERROR,
                'engine': engine_ver,
                'confidence_scale': ZIG_CONF_SCALE,
                'source_frame': source_frame,
                'lang': lang,
                'preprocessing': preprocessing,
                'detail': (stderr_txt or stdout_txt or 'non-zero exit').strip()[:240],
                'items': [],
                'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
            }

        try:
            data = json.loads(stdout_txt)
        except ValueError as e:
            return {
                'status': OCR_ERROR,
                'engine': engine_ver,
                'confidence_scale': ZIG_CONF_SCALE,
                'source_frame': source_frame,
                'lang': lang,
                'preprocessing': preprocessing,
                'detail': f'invalid JSON from flowsight-ocr-zig: {e}',
                'items': [],
                'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
            }

    if data.get('status') == OCR_ERROR:
        return {
            'status': OCR_ERROR,
            'engine': engine_ver,
            'confidence_scale': ZIG_CONF_SCALE,
            'source_frame': source_frame,
            'lang': lang,
            'preprocessing': preprocessing,
            'detail': str(data.get('detail', 'zig OCR error'))[:240],
            'items': [],
            'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        }

    items: list[dict[str, Any]] = []
    for raw_it in data.get('items', []):
        bx = raw_it.get('bbox', [0, 0, 0, 0])
        conf = float(raw_it.get('confidence', 0.0))
        # High shape similarity can still come from a periodic pattern.
        uncertain = raw_it.get('status') == OCR_UNCERTAIN or conf < min_observed_conf
        items.append({
            'text': raw_it.get('text', ''),
            'bbox': [offset_x + int(bx[0]), offset_y + int(bx[1]), offset_x + int(bx[2]), offset_y + int(bx[3])],
            'confidence': round(conf, 1),
            'min_word_confidence': round(float(raw_it.get('min_char_confidence', conf)), 1),
            'confidence_scale': ZIG_CONF_SCALE,
            'engine': engine_ver,
            'source_frame': source_frame,
            'status': OCR_UNCERTAIN if uncertain else OCR_OBSERVED,
        })
        if raw_it.get('uncertainty_reason'):
            items[-1]['uncertainty_reason'] = raw_it['uncertainty_reason']

    items = _order_items_column_aware(items)
    for idx, it in enumerate(items):
        it['id'] = f'O{idx}'

    if not items:
        overall = OCR_EMPTY
        detail = '0 line(s) extracted; empty result does NOT prove absence of text'
    else:
        overall = OCR_OBSERVED if any(it['status'] == OCR_OBSERVED for it in items) else OCR_UNCERTAIN
        # Timing stays in `zig_ocr_ms`; keeping it out of `detail` makes the text deterministic.
        detail = f'{len(items)} line(s) extracted via zig shape OCR; empty result does NOT prove absence of text'

    return {
        'status': overall,
        'engine': engine_ver,
        'confidence_scale': ZIG_CONF_SCALE,
        'source_frame': source_frame,
        'lang': lang,
        'preprocessing': preprocessing,
        'detail': detail,
        'items': items,
        'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        'zig_ocr_ms': data.get('ocr_ms'),
    }


def run_ocr(
    rgb: np.ndarray,
    offset_x: int,
    offset_y: int,
    source_frame: str,
    lang: str = 'eng',
    min_observed_conf: float = DEFAULT_MIN_OBSERVED_CONF,
    psm: int = 11,
    timeout_s: float = 30.0,
    backend: str = 'auto',
    provider: Callable[..., dict[str, Any]] | None = None,
    rec_model_path: str | None = None,
) -> dict[str, Any]:
    """Run local OCR and attach a `provenance` record (see `ocr_provenance`).

    Same arguments and result as `_run_ocr_core`, plus `provenance`.
    """
    res = _run_ocr_core(
        rgb, offset_x, offset_y, source_frame, lang=lang, min_observed_conf=min_observed_conf,
        psm=psm, timeout_s=timeout_s, backend=backend, provider=provider, rec_model_path=rec_model_path,
    )
    bmode = (backend or 'auto').strip().lower()
    if provider is not None:
        res.setdefault('provenance', {
            'backend_requested': bmode,
            'backend_used': 'provider',
            'engine': res.get('engine'),
        })
        return res
    if res.get('status') == OCR_ABSENT:
        used = 'none'
    else:
        tess_avail = detect_tesseract_engine()[0] is not None if bmode == 'auto' else False
        used = _resolve_backend(bmode, tess_avail)
    eff_rec = rec_model_path or os.environ.get(FLOWSIGHT_OCR_REC_MODEL_ENV) or None
    res['provenance'] = ocr_provenance(
        bmode, used, res, min_observed_conf=min_observed_conf, psm=psm, rec_model_path=eff_rec,
    )
    return res


def _run_ocr_core(
    rgb: np.ndarray,
    offset_x: int,
    offset_y: int,
    source_frame: str,
    lang: str = 'eng',
    min_observed_conf: float = DEFAULT_MIN_OBSERVED_CONF,
    psm: int = 11,
    timeout_s: float = 30.0,
    backend: str = 'auto',
    provider: Callable[..., dict[str, Any]] | None = None,
    rec_model_path: str | None = None,
) -> dict[str, Any]:
    """Run local OCR (`tesseract` or `rapidocr-onnxruntime`) over an RGB array.

    `backend`:
      - 'auto' (default): uses `tesseract` if on PATH, else `rapidocr-onnxruntime` if installed, else `OCR_ABSENT`.
      - 'tesseract': require local tesseract binary (returns `OCR_ABSENT` if missing).
      - 'rapidocr': require local rapidocr-onnxruntime (returns `OCR_ABSENT` if missing).
    `rec_model_path`: optional local ONNX recognition model path for RapidOCR (or set
      env var `FLOWSIGHT_OCR_REC_MODEL=/path/to/latin_PP-OCRv3_rec_infer.onnx` to preserve Spanish diacritics).
    Never fabricates text when no local OCR engine is available.
    """
    t0 = time.perf_counter()
    if provider is not None:
        res = provider(rgb, offset_x=offset_x, offset_y=offset_y, source_frame=source_frame, lang=lang)
        res.setdefault('elapsed_ms', round((time.perf_counter() - t0) * 1000.0, 2))
        res.setdefault('cache', 'BYPASS')
        return res

    bmode = (backend or 'auto').strip().lower()
    eff_rec = rec_model_path or os.environ.get(FLOWSIGHT_OCR_REC_MODEL_ENV) or None

    # Resolve effective backend before cache lookup so 'auto' and 'rapidocr'/'tesseract'/'zig' share or separate cleanly
    tess, engine_ver = detect_tesseract_engine()
    eff_backend = _resolve_backend(bmode, bool(tess))

    cached_res, cache_status = _get_cached_ocr(
        rgb, offset_x, offset_y, eff_backend, lang, min_observed_conf, psm, eff_rec
    )
    if cached_res is not None:
        cached_res['source_frame'] = source_frame
        return cached_res

    if eff_backend == 'zig':
        res = _run_zig_ocr(rgb, offset_x, offset_y, source_frame, lang, min_observed_conf, timeout_s=timeout_s)
        res['cache'] = 'MISS'
        if res['status'] not in (OCR_ABSENT, OCR_ERROR):
            _set_cached_ocr(rgb, offset_x, offset_y, eff_backend, lang, min_observed_conf, psm, res, eff_rec)
        return res

    if eff_backend == 'rapidocr':
        if bmode == 'auto' and not detect_rapidocr_engine()[0]:
            res = {
                'status': OCR_ABSENT,
                'engine': 'none',
                'confidence_scale': TESSERACT_CONF_SCALE,
                'source_frame': source_frame,
                'lang': lang,
                'preprocessing': 'none',
                'detail': 'no local OCR engine available (tesseract absent on PATH; rapidocr-onnxruntime absent)',
                'note': 'OCR_ABSENT means text could not be read; it does NOT prove the screen has no text.',
                'items': [],
                'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
                'cache': 'MISS',
            }
            return res
        res = _run_rapidocr(rgb, offset_x, offset_y, source_frame, lang, min_observed_conf, rec_model_path=eff_rec)
        res['cache'] = 'MISS'
        if res['status'] not in (OCR_ABSENT, OCR_ERROR):
            _set_cached_ocr(rgb, offset_x, offset_y, eff_backend, lang, min_observed_conf, psm, res, eff_rec)
        return res

    if not tess:
        return {
            'status': OCR_ABSENT,
            'engine': 'none',
            'confidence_scale': TESSERACT_CONF_SCALE,
            'source_frame': source_frame,
            'lang': lang,
            'preprocessing': 'none',
            'detail': 'no local OCR engine available (tesseract absent on PATH)',
            'note': 'OCR_ABSENT means text could not be read; it does NOT prove the screen has no text.',
            'items': [],
            'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
            'cache': 'MISS',
        }

    # Dark-mode screenshots often read markedly better when inverted to dark-on-light for Tesseract.
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    med_luma = float(np.median(luma))
    if med_luma < 110.0:
        ocr_img = 255 - rgb
        preproc = 'inverted_for_dark_theme'
    else:
        ocr_img = rgb
        preproc = 'native_rgb'

    try:
        with tempfile.NamedTemporaryFile(suffix='.png') as tf:
            Image.fromarray(ocr_img, mode='RGB').save(tf.name, format='PNG')
            proc = subprocess.run(
                [tess, tf.name, 'stdout', '-l', lang, '--psm', str(psm), 'tsv'],
                capture_output=True, text=True, timeout=timeout_s,
            )
    except (OSError, subprocess.SubprocessError) as e:
        return {
            'status': OCR_ERROR,
            'engine': engine_ver,
            'confidence_scale': TESSERACT_CONF_SCALE,
            'source_frame': source_frame,
            'lang': lang,
            'preprocessing': preproc,
            'detail': f'tesseract execution failed: {e}',
            'items': [],
            'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if proc.returncode != 0:
        return {
            'status': OCR_ERROR,
            'engine': engine_ver,
            'confidence_scale': TESSERACT_CONF_SCALE,
            'source_frame': source_frame,
            'lang': lang,
            'preprocessing': preproc,
            'detail': (proc.stderr or proc.stdout or 'non-zero exit').strip()[:240],
            'items': [],
            'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Group TSV word entries by (page, block, par, line)
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for ln in proc.stdout.splitlines()[1:]:
        cols = ln.split('\t')
        if len(cols) < 12:
            continue
        txt = cols[11].strip()
        if not txt:
            continue
        try:
            conf = float(cols[10])
            x, y, bw, bh = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
        except ValueError:
            continue
        if conf < 0 or bw <= 0 or bh <= 0:
            continue
        key = (cols[1], cols[2], cols[3], cols[4])
        grouped.setdefault(key, []).append({
            'x0': x, 'y0': y, 'x1': x + bw, 'y1': y + bh, 'text': txt, 'conf': conf,
        })

    items: list[dict[str, Any]] = []
    for words in grouped.values():
        words.sort(key=lambda w: w['x0'])
        x0 = min(w['x0'] for w in words)
        y0 = min(w['y0'] for w in words)
        x1 = max(w['x1'] for w in words)
        y1 = max(w['y1'] for w in words)
        text = ' '.join(w['text'] for w in words)
        mean_conf = round(sum(w['conf'] for w in words) / len(words), 1)
        min_conf = round(min(w['conf'] for w in words), 1)
        st = OCR_OBSERVED if mean_conf >= min_observed_conf else OCR_UNCERTAIN
        items.append({
            'text': text,
            'bbox': [offset_x + x0, offset_y + y0, offset_x + x1, offset_y + y1],
            'confidence': mean_conf,
            'min_word_confidence': min_conf,
            'confidence_scale': TESSERACT_CONF_SCALE,
            'engine': engine_ver,
            'source_frame': source_frame,
            'status': st,
        })

    # Column-aware ordering
    items = _order_items_column_aware(items)

    for idx, it in enumerate(items):
        it['id'] = f'O{idx}'

    # Determine overall status: OCR_EMPTY if zero items, else based on item statuses
    if not items:
        overall = OCR_EMPTY
        detail = '0 line(s) extracted; empty result does NOT prove absence of text'
    else:
        overall = OCR_OBSERVED if any(it['status'] == OCR_OBSERVED for it in items) else OCR_UNCERTAIN
        detail = f'{len(items)} line(s) extracted; empty result does NOT prove absence of text'
    res = {
        'status': overall,
        'engine': engine_ver,
        'confidence_scale': TESSERACT_CONF_SCALE,
        'source_frame': source_frame,
        'lang': lang,
        'preprocessing': preproc,
        'detail': detail,
        'items': items,
        'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        'cache': 'MISS',
    }
    _set_cached_ocr(rgb, offset_x, offset_y, eff_backend, lang, min_observed_conf, psm, res, eff_rec)
    return res


# ============================================================================
# Geometric text <-> control association (explicit geometry, no blind proximity)
# ============================================================================

def _intersection_area(a: list[int], b: list[int]) -> int:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0
    return (ix1 - ix0) * (iy1 - iy0)


def _area(box: list[int]) -> int:
    return max(1, (box[2] - box[0]) * (box[3] - box[1]))


def _center(box: list[int]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def _panel_for_box(box: list[int], panels: list[dict[str, Any]]) -> str | None:
    best_id = None
    best_ratio = 0.0
    a = _area(box)
    for p in panels:
        r = _intersection_area(p['global_bbox'], box) / a
        if r >= 0.55 and r > best_ratio:
            best_ratio = r
            best_id = p['id']
    return best_id


def associate_text_to_controls(
    controls: list[dict[str, Any]],
    ocr_result: dict[str, Any],
    panels: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Associate OCR fragments to UI controls using explicit geometry & conflict detection.

    Rules:
      1. Containment (`inter / text_area >= 0.55`) -> candidate for `TEXT_INSIDE`.
         - If a text fragment has containment `>= 0.30` in >=2 distinct controls ->
           `AMBIGUOUS_ASSOCIATION` for both controls (never silently choose one).
         - Multiple disjoint fragments contained in the same control are merged in
           reading order `(y_band, x0)`.
      2. External label association (`LABEL_ASSOCIATED`):
         - Only for fragments NOT contained in any control.
         - Must be panel-compatible (same panel when both have panel assignments).
         - Must satisfy explicit UI label geometry:
           * LEFT-OF control: horizontal gap in `[-6, max(160, 2.5*ctrl_h)]` and vertical overlap >= 0.35.
           * ABOVE control: vertical gap in `[-6, max(44, 1.4*ctrl_h)]` and horizontal overlap >= 0.25 or left-edge alignment `<= 40px`.
         - If >=2 controls compete within score margin `0.15` (relative closeness) ->
           `AMBIGUOUS_ASSOCIATION` with explicit candidate list + geometry evidence!
      3. Controls with no matched OCR get `NO_TEXT_EVIDENCE` with explicit cause
         (`OCR_ABSENT`, `OCR_ERROR`, or `no_ocr_fragment_matched`).
    """
    t0 = time.perf_counter()
    panels = panels or []
    ocr_status = ocr_result.get('status', OCR_ABSENT)
    items = ocr_result.get('items', []) or []

    # Annotate OCR items with panel membership
    item_panel = {it['id']: _panel_for_box(it['bbox'], panels) for it in items}

    # Per-control accumulators
    inside_frags: dict[str, list[dict[str, Any]]] = {c['id']: [] for c in controls}
    label_frags: dict[str, list[dict[str, Any]]] = {c['id']: [] for c in controls}
    ambig_records: dict[str, list[dict[str, Any]]] = {c['id']: [] for c in controls}
    global_ambiguities: list[dict[str, Any]] = []

    if ocr_status in (OCR_ABSENT, OCR_ERROR) or not items:
        reason = ocr_status if ocr_status in (OCR_ABSENT, OCR_ERROR) else 'no_ocr_fragment_matched'
        enriched = []
        for c in controls:
            nc = dict(c)
            nc['text'] = None
            nc['text_source'] = ocr_status if ocr_status in (OCR_ABSENT, OCR_ERROR) else 'NONE'
            nc['text_confidence'] = None
            nc['association'] = ASSOC_NONE
            nc['association_reason'] = reason
            nc['ocr_ids'] = []
            nc['association_candidates'] = []
            enriched.append(nc)
        return {
            'controls': enriched,
            'unmatched_ocr_ids': [it['id'] for it in items],
            'ambiguities': [],
            'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
        }

    assigned_ocr_ids: set[str] = set()

    # Phase 1: Containment / intersection (`TEXT_INSIDE`)
    external_items: list[dict[str, Any]] = []
    for it in items:
        tb = it['bbox']
        ta = _area(tb)
        tcx, tcy = _center(tb)
        hits = []
        for c in controls:
            cb = c['global_bbox']
            inter = _intersection_area(cb, tb)
            if inter <= 0:
                continue
            cov = inter / ta
            iou = inter / max(1, ta + _area(cb) - inter)
            ccx, ccy = _center(cb)
            cdist = math.hypot(tcx - ccx, tcy - ccy)
            if cov >= 0.30:
                hits.append({
                    'control_id': c['id'],
                    'coverage': round(cov, 3),
                    'iou': round(iou, 3),
                    'center_dist': round(cdist, 1),
                    'ctrl_area': _area(cb),
                })
        if not hits:
            external_items.append(it)
            continue

        # Prefer innermost (smallest) containing control when nested (e.g. button inside card),
        # UNLESS two non-nested controls both claim substantial overlap (>= 0.30).
        hits.sort(key=lambda h: (-h['coverage'], h['ctrl_area'], h['center_dist']))
        strong = [h for h in hits if h['coverage'] >= 0.55]
        if len(strong) >= 2:
            # Check if one control strictly contains the other (nested card vs inner button)
            c_map = {c['id']: c['global_bbox'] for c in controls}
            top0, top1 = strong[0], strong[1]
            b0, b1 = c_map[top0['control_id']], c_map[top1['control_id']]
            nested = (
                _intersection_area(b0, b1) / min(_area(b0), _area(b1)) >= 0.85
            )
            if nested:
                # Assign to the smaller (more specific) control
                winner = top0 if _area(b0) <= _area(b1) else top1
                inside_frags[winner['control_id']].append({'item': it, 'evidence': winner})
                assigned_ocr_ids.add(it['id'])
            else:
                rec = {
                    'ocr_id': it['id'],
                    'text': it['text'],
                    'bbox': tb,
                    'reason': 'text_fragment_overlaps_multiple_controls',
                    'candidates': strong,
                }
                global_ambiguities.append(rec)
                for h in strong:
                    ambig_records[h['control_id']].append(rec)
                assigned_ocr_ids.add(it['id'])
        elif len(strong) == 1:
            # Check if another non-nested control also has significant partial overlap (>= 0.35)
            other_conflict = [h for h in hits if h['control_id'] != strong[0]['control_id'] and h['coverage'] >= 0.35]
            c_map = {c['id']: c['global_bbox'] for c in controls}
            b0 = c_map[strong[0]['control_id']]
            real_conflicts = [
                h for h in other_conflict
                if _intersection_area(b0, c_map[h['control_id']]) / min(_area(b0), _area(c_map[h['control_id']])) < 0.85
            ]
            if real_conflicts:
                rec = {
                    'ocr_id': it['id'],
                    'text': it['text'],
                    'bbox': tb,
                    'reason': 'partial_overlap_conflict_between_controls',
                    'candidates': [strong[0]] + real_conflicts,
                }
                global_ambiguities.append(rec)
                for h in rec['candidates']:
                    ambig_records[h['control_id']].append(rec)
                assigned_ocr_ids.add(it['id'])
            else:
                inside_frags[strong[0]['control_id']].append({'item': it, 'evidence': strong[0]})
                assigned_ocr_ids.add(it['id'])
        else:
            # All overlaps in [0.30, 0.55): ambiguous straddling border
            rec = {
                'ocr_id': it['id'],
                'text': it['text'],
                'bbox': tb,
                'reason': 'partial_border_straddle',
                'candidates': hits,
            }
            global_ambiguities.append(rec)
            for h in hits:
                ambig_records[h['control_id']].append(rec)
            assigned_ocr_ids.add(it['id'])

    # Phase 2: External label association (`LABEL_ASSOCIATED` vs `AMBIGUOUS_ASSOCIATION`)
    for it in external_items:
        tb = it['bbox']
        tx0, ty0, tx1, ty1 = tb
        tw, th = max(1, tx1 - tx0), max(1, ty1 - ty0)
        tcx, tcy = _center(tb)
        tp = item_panel.get(it['id'])

        cands = []
        for c in controls:
            # Prefer associating external labels with controls that don't already have strong
            # full-text inside, OR inputs/bordered boxes (but still evaluate all for conflict detection!)
            cb = c['global_bbox']
            cx0, cy0, cx1, cy1 = cb
            cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
            ccx, ccy = _center(cb)
            cp = c.get('inside_panel')
            if tp is not None and cp is not None and tp != cp:
                continue  # Never associate a label across different UI panels

            # Relation A: Label immediately LEFT of control
            v_ov = max(0, min(ty1, cy1) - max(ty0, cy0)) / min(th, ch)
            h_gap_left = cx0 - tx1
            left_limit = max(160.0, 2.5 * ch)
            if -6 <= h_gap_left <= left_limit and v_ov >= 0.35:
                gap = max(0.0, float(h_gap_left))
                score = max(0.0, 1.0 - gap / (left_limit + 1.0)) * (0.65 + 0.35 * v_ov)
                cands.append({
                    'control_id': c['id'],
                    'relation': 'left_of',
                    'edge_gap_px': round(gap, 1),
                    'center_dist_px': round(math.hypot(tcx - ccx, tcy - ccy), 1),
                    'alignment': round(v_ov, 2),
                    'score': round(score, 3),
                })
                continue

            # Relation B: Label immediately ABOVE control
            h_ov = max(0, min(tx1, cx1) - max(tx0, cx0)) / min(tw, cw)
            left_align = abs(tx0 - cx0) <= 44
            v_gap_above = cy0 - ty1
            above_limit = max(44.0, 1.4 * ch)
            if -6 <= v_gap_above <= above_limit and (h_ov >= 0.25 or left_align):
                gap = max(0.0, float(v_gap_above))
                align_bonus = max(h_ov, 1.0 - abs(tx0 - cx0) / 50.0 if left_align else 0.0)
                score = max(0.0, 1.0 - gap / (above_limit + 1.0)) * (0.60 + 0.40 * align_bonus)
                cands.append({
                    'control_id': c['id'],
                    'relation': 'above',
                    'edge_gap_px': round(gap, 1),
                    'center_dist_px': round(math.hypot(tcx - ccx, tcy - ccy), 1),
                    'alignment': round(align_bonus, 2),
                    'score': round(score, 3),
                })

        if not cands:
            continue
        cands.sort(key=lambda z: (-z['score'], z['edge_gap_px'], z['center_dist_px']))
        if len(cands) >= 2 and (cands[0]['score'] - cands[1]['score']) <= 0.15:
            # Ambiguous external label between >=2 nearby controls: NEVER pick arbitrarily
            rec = {
                'ocr_id': it['id'],
                'text': it['text'],
                'bbox': tb,
                'reason': 'external_label_ambiguous_between_controls',
                'candidates': cands[:3],
            }
            global_ambiguities.append(rec)
            for h in cands[:2]:
                ambig_records[h['control_id']].append(rec)
            assigned_ocr_ids.add(it['id'])
        elif cands[0]['score'] >= 0.35:
            label_frags[cands[0]['control_id']].append({'item': it, 'evidence': cands[0]})
            assigned_ocr_ids.add(it['id'])

    # Phase 3: Assemble per-control text & association status
    enriched_controls: list[dict[str, Any]] = []
    for c in controls:
        cid = c['id']
        nc = dict(c)
        ins = inside_frags[cid]
        lbl = label_frags[cid]
        amb = ambig_records[cid]

        if amb and not ins:
            nc['text'] = None
            nc['text_source'] = OCR_UNCERTAIN
            nc['text_confidence'] = None
            nc['association'] = ASSOC_AMBIGUOUS
            nc['association_reason'] = amb[0]['reason']
            nc['ocr_ids'] = [a['ocr_id'] for a in amb]
            nc['association_candidates'] = amb
        elif ins:
            ins.sort(key=lambda x: (x['item']['bbox'][1] // 10, x['item']['bbox'][0]))
            merged_txt = ' '.join(x['item']['text'] for x in ins)
            min_conf = min(x['item']['confidence'] for x in ins)
            worst_st = OCR_UNCERTAIN if any(x['item']['status'] == OCR_UNCERTAIN for x in ins) else OCR_OBSERVED
            nc['text'] = merged_txt
            nc['text_source'] = worst_st
            nc['text_confidence'] = min_conf
            nc['association'] = ASSOC_INSIDE
            nc['association_reason'] = f'contained_fragments={len(ins)}'
            nc['ocr_ids'] = [x['item']['id'] for x in ins]
            nc['association_candidates'] = amb
            if lbl:
                lbl.sort(key=lambda x: x['evidence']['edge_gap_px'])
                nc['external_label'] = ' '.join(x['item']['text'] for x in lbl)
        elif lbl:
            lbl.sort(key=lambda x: (x['evidence']['edge_gap_px'], x['item']['bbox'][0]))
            merged_txt = ' '.join(x['item']['text'] for x in lbl)
            min_conf = min(x['item']['confidence'] for x in lbl)
            worst_st = OCR_UNCERTAIN if any(x['item']['status'] == OCR_UNCERTAIN for x in lbl) else OCR_OBSERVED
            nc['text'] = merged_txt
            nc['text_source'] = worst_st
            nc['text_confidence'] = min_conf
            nc['association'] = ASSOC_LABEL
            nc['association_reason'] = f'{lbl[0]["evidence"]["relation"]} gap={lbl[0]["evidence"]["edge_gap_px"]}px'
            nc['ocr_ids'] = [x['item']['id'] for x in lbl]
            nc['association_candidates'] = []
        else:
            nc['text'] = None
            nc['text_source'] = 'NONE'
            nc['text_confidence'] = None
            nc['association'] = ASSOC_NONE
            nc['association_reason'] = 'no_ocr_fragment_matched'
            nc['ocr_ids'] = []
            nc['association_candidates'] = []

        enriched_controls.append(nc)

    unmatched = [it['id'] for it in items if it['id'] not in assigned_ocr_ids]
    return {
        'controls': enriched_controls,
        'unmatched_ocr_ids': unmatched,
        'ambiguities': global_ambiguities,
        'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2),
    }
