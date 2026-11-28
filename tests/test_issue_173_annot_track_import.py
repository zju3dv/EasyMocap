import importlib
import importlib.util
import math
import os
import sys
import types


def _has_working_numpy():
    try:
        import numpy as np_check
    except ImportError:
        return False
    return hasattr(np_check, 'ndarray')


def _install_shims_if_needed(monkeypatch):
    if not _has_working_numpy():
        class _FakeArray(list):
            @property
            def shape(self):
                if not self:
                    return (0,)
                if isinstance(self[0], (list, _FakeArray)):
                    if self[0] and isinstance(self[0][0], (list, _FakeArray)):
                        return (len(self), len(self[0]), len(self[0][0]))
                    return (len(self), len(self[0]))
                return (len(self),)

            def __getitem__(self, idx):
                if isinstance(idx, tuple):
                    return self
                val = super().__getitem__(idx)
                if isinstance(idx, slice):
                    return _FakeArray(val)
                return val

        def _to_array(x):
            if isinstance(x, _FakeArray):
                return x
            if isinstance(x, (list, tuple)):
                return _FakeArray(
                    [_to_array(v) if isinstance(v, (list, tuple)) else v for v in x]
                )
            return x

        fake_np = types.ModuleType('numpy')
        fake_np.ndarray = _FakeArray
        fake_np.float32 = float
        fake_np.int64 = int
        fake_np.uint8 = int
        fake_np.pi = math.pi
        fake_np.array = lambda x, dtype=None: _to_array(x)
        fake_np.asarray = lambda x, dtype=None: _to_array(x)
        fake_np.zeros = (
            lambda shape, dtype=None: _FakeArray([0.0] * shape)
            if isinstance(shape, int)
            else _FakeArray()
        )
        fake_np.ones = (
            lambda shape, dtype=None: _FakeArray([1.0] * shape)
            if isinstance(shape, int)
            else _FakeArray()
        )
        fake_np.sqrt = lambda x: x
        fake_np.linalg = types.SimpleNamespace(norm=lambda x, axis=-1: x)
        fake_np.sum = lambda x, axis=-1: x
        fake_np.where = lambda cond: ([], [])
        monkeypatch.setitem(sys.modules, 'numpy', fake_np)

    fake_cv2 = types.ModuleType('cv2')
    fake_cv2.FONT_HERSHEY_SIMPLEX = 0
    fake_cv2.INTER_NEAREST = 0
    fake_cv2.LINE_AA = 16

    fake_annot_vis = types.ModuleType('easymocap.annotator.basic_visualize')
    fake_annot_vis.vis_point = lambda *a, **kw: None
    fake_annot_vis.vis_line = lambda *a, **kw: None
    fake_annot_vis.vis_bbox = lambda *a, **kw: None
    fake_annot_vis.plot_bbox_body = lambda *a, **kw: None
    fake_annot_vis.plot_skeleton = lambda *a, **kw: None
    fake_annot_vis.plot_text = lambda *a, **kw: None
    fake_annot_vis.vis_active_bbox = lambda *a, **kw: None
    fake_annot_vis.plot_bbox_factory = lambda *a, **kw: (lambda *x, **y: None)

    fake_basic_annot = types.ModuleType('easymocap.annotator.basic_annotator')
    fake_basic_annot.load_parser = lambda *a, **kw: None
    fake_basic_annot.parse_parser = lambda *a, **kw: None
    fake_basic_annot.AnnotBase = object
    fake_basic_annot.AnnotMV = object

    fake_dataset_cfg = types.ModuleType('easymocap.dataset.config')
    fake_dataset_cfg.CONFIG = {}

    monkeypatch.setitem(sys.modules, 'cv2', fake_cv2)
    monkeypatch.setitem(
        sys.modules, 'easymocap.annotator.basic_visualize', fake_annot_vis
    )
    monkeypatch.setitem(
        sys.modules, 'easymocap.annotator.basic_annotator', fake_basic_annot
    )
    monkeypatch.setitem(
        sys.modules, 'easymocap.dataset', types.ModuleType('easymocap.dataset')
    )
    monkeypatch.setitem(sys.modules, 'easymocap.dataset.config', fake_dataset_cfg)


def test_annot_track_imports_auto_pose_track(monkeypatch):
    _install_shims_if_needed(monkeypatch)
    for mod_name in list(sys.modules):
        is_annot = mod_name == 'easymocap.annotator' or mod_name.startswith(
            'easymocap.annotator.'
        )
        if is_annot and mod_name not in (
            'easymocap.annotator.basic_visualize',
            'easymocap.annotator.basic_annotator',
        ):
            sys.modules.pop(mod_name, None)

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script_path = os.path.join(repo_root, 'apps', 'annotation', 'annot_track.py')
    spec = importlib.util.spec_from_file_location('annot_track_under_test', script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    annotator = importlib.import_module('easymocap.annotator')
    assert hasattr(annotator, 'auto_pose_track')
    assert callable(annotator.auto_pose_track)
    assert mod.auto_pose_track is annotator.auto_pose_track
    assert annotator.auto_pose_track(types.SimpleNamespace(frame=0), {}) == 0
