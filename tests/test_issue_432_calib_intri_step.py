import json
import os
import runpy
import sys
import types

import pytest


class _FakeArray(list):
    @property
    def shape(self):
        if self and isinstance(self[0], (list, _FakeArray)):
            return (len(self), len(self[0]))
        return (len(self),)

    def sum(self):
        if self and isinstance(self[0], (list, _FakeArray)):
            return sum(sum(row) for row in self)
        return sum(1 if v is True else (0 if v is False else v) for v in self)

    def __gt__(self, other):
        return _FakeArray([v > other for v in self])

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            r, c = idx
            if isinstance(r, slice):
                rows = super().__getitem__(r)
            else:
                rows = [super().__getitem__(r)]
            if isinstance(c, slice):
                out = _FakeArray([_FakeArray(row[c]) for row in rows])
                return out if isinstance(r, slice) else out[0]
            out = _FakeArray([row[c] for row in rows])
            return out if isinstance(r, slice) else out[0]
        val = super().__getitem__(idx)
        if isinstance(idx, slice):
            return _FakeArray(val)
        return val


def _to_fake_array(x, dtype=None):
    if isinstance(x, _FakeArray):
        return x
    if isinstance(x, (list, tuple)):
        return _FakeArray(
            [_to_fake_array(v) if isinstance(v, (list, tuple)) else v for v in x]
        )
    return x


def _read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _has_attr(mod_name, attr):
    try:
        mod = __import__(mod_name)
    except ImportError:
        return False
    return hasattr(mod, attr)


def _install_shims_if_needed(monkeypatch):
    if not _has_attr('numpy', 'ndarray'):
        fake_np = types.ModuleType('numpy')
        fake_np.ndarray = _FakeArray
        fake_np.float32 = float
        fake_np.array = lambda x, dtype=None: _to_fake_array(x, dtype=dtype)
        fake_np.ascontiguousarray = lambda x: x
        fake_np.stack = lambda x: _FakeArray(list(x))
        fake_np.linalg = types.SimpleNamespace(norm=lambda x, axis=-1: 0.0)
        monkeypatch.setitem(sys.modules, 'numpy', fake_np)

    if not _has_attr('tqdm', 'tqdm'):
        fake_tqdm = types.ModuleType('tqdm')
        fake_tqdm.tqdm = lambda it, *a, **kw: it
        monkeypatch.setitem(sys.modules, 'tqdm', fake_tqdm)

    fake_cv2 = types.ModuleType('cv2')
    fake_cv2.CALIB_FIX_K3 = 0
    fake_cv2.INTER_LINEAR = 1
    fake_cv2.FONT_HERSHEY_SIMPLEX = 0
    fake_cv2.getOptimalNewCameraMatrix = lambda K, *a, **kw: (K, None)
    fake_cv2.initUndistortRectifyMap = lambda *a, **kw: (None, None)
    fake_cv2.remap = lambda img, mapx, mapy, interp: img
    fake_cv2.imwrite = lambda path, img: True

    fake_debug = types.ModuleType('easymocap.mytools.debug_utils')
    fake_debug.log = lambda *a, **kw: None
    fake_debug.mywarn = lambda *a, **kw: None

    fake_vis = types.ModuleType('easymocap.mytools.vis_base')
    fake_vis.plot_points2d = lambda *a, **kw: None

    class _DummyTimer:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    fake_mytools = types.ModuleType('easymocap.mytools')
    fake_mytools.write_intri = lambda *a, **kw: None
    fake_mytools.read_json = _read_json
    fake_mytools.Timer = _DummyTimer

    fake_chess = types.ModuleType('easymocap.annotator.chessboard')
    fake_chess.get_lines_chessboard = lambda *a, **kw: None

    monkeypatch.setitem(sys.modules, 'cv2', fake_cv2)
    monkeypatch.setitem(sys.modules, 'easymocap.mytools.debug_utils', fake_debug)
    monkeypatch.setitem(sys.modules, 'easymocap.mytools.vis_base', fake_vis)
    monkeypatch.setitem(sys.modules, 'easymocap.mytools', fake_mytools)
    monkeypatch.setitem(
        sys.modules, 'easymocap.annotator', types.ModuleType('easymocap.annotator')
    )
    monkeypatch.setitem(sys.modules, 'easymocap.annotator.chessboard', fake_chess)


def _prepare_calib_dataset(tmp_path, count=6):
    cam_dir = tmp_path / 'images' / '01'
    chess_dir = tmp_path / 'chessboard' / '01'
    cam_dir.mkdir(parents=True)
    chess_dir.mkdir(parents=True)
    chess_payload = json.dumps(
        {
            'keypoints3d': [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            'keypoints2d': [[10.0, 10.0, 1.0], [20.0, 10.0, 1.0]],
        }
    )
    for i in range(count):
        (cam_dir / f'{i:06d}.jpg').write_bytes(b'')
        (chess_dir / f'{i:06d}.json').write_text(chess_payload, encoding='utf-8')


@pytest.mark.parametrize('extra_flags', [[], ['--share_intri']])
def test_calib_intri_cli_accepts_step_flag_and_subsamples(
    tmp_path, monkeypatch, extra_flags
):
    _install_shims_if_needed(monkeypatch)
    _prepare_calib_dataset(tmp_path, count=6)

    import cv2

    monkeypatch.setattr(
        cv2,
        'imread',
        lambda *a, **kw: types.SimpleNamespace(shape=(480, 640)),
        raising=False,
    )
    calibrated = {}

    def _fake_calibrate(k3ds, k2ds, size, *a, **kw):
        calibrated['count'] = len(k2ds)
        return (0.0, [[1.0]], [[0.0]], [], [])

    monkeypatch.setattr(cv2, 'calibrateCamera', _fake_calibrate, raising=False)

    import easymocap.mytools as mytools

    written = {}
    monkeypatch.setattr(
        mytools,
        'write_intri',
        lambda outname, cameras: written.update(
            {'outname': outname, 'cameras': cameras}
        ),
        raising=False,
    )

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script_path = os.path.join(repo_root, 'apps', 'calibration', 'calib_intri.py')
    monkeypatch.setattr(
        sys, 'argv', [script_path, str(tmp_path), '--step', '5', *extra_flags]
    )

    ns = runpy.run_path(script_path, run_name='__main__')
    assert ns['args'].step == 5
    assert calibrated['count'] == 2
    assert os.path.basename(written['outname']) == 'intri.yml'


def test_calib_intri_cli_rejects_nonpositive_step(tmp_path, monkeypatch):
    _install_shims_if_needed(monkeypatch)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script_path = os.path.join(repo_root, 'apps', 'calibration', 'calib_intri.py')
    monkeypatch.setattr(sys, 'argv', [script_path, str(tmp_path), '--step', '0'])
    with pytest.raises((SystemExit, ValueError)):
        runpy.run_path(script_path, run_name='__main__')
