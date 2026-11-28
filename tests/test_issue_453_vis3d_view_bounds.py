import importlib
import sys
import types


class _FakeArray(list):
    @property
    def ndim(self):
        if self and isinstance(self[0], (list, _FakeArray)):
            return 2
        return 1

    @property
    def shape(self):
        if self and isinstance(self[0], (list, _FakeArray)):
            return (len(self), len(self[0]))
        return (len(self),)

    def copy(self):
        return _FakeArray(
            [row.copy() if hasattr(row, 'copy') else list(row) for row in self]
        )

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            return self
        val = super().__getitem__(idx)
        if isinstance(idx, slice):
            return _FakeArray(val)
        return val

    def __setitem__(self, idx, val):
        if isinstance(idx, tuple):
            return
        super().__setitem__(idx, val)

    def __mul__(self, other):
        return self


def _has_attr(mod_name, attr):
    try:
        mod = importlib.import_module(mod_name)
    except (ImportError, AttributeError):
        return False
    return hasattr(mod, attr)


def _install_shims_if_needed(monkeypatch):
    has_np = _has_attr('numpy', 'ndarray')
    if not has_np:
        fake_np = types.ModuleType('numpy')
        fake_np.ndarray = _FakeArray
        fake_np.uint8 = int
        fake_np.array = lambda x, dtype=None: _FakeArray(list(x))
        fake_np.zeros = lambda shape, dtype=None: _FakeArray(
            [[[0, 0, 0] for _ in range(shape[1])] for _ in range(shape[0])]
        )
        monkeypatch.setitem(sys.modules, 'numpy', fake_np)

    if not (has_np and _has_attr('cv2', 'imread')):
        fake_cv2 = types.ModuleType('cv2')
        fake_cv2.imread = lambda path: _FakeArray([[1, 2], [3, 4]])
        fake_cv2.resize = lambda img, dsize, fx=1.0, fy=1.0: img
        monkeypatch.setitem(sys.modules, 'cv2', fake_cv2)

    if not _has_attr('tqdm', 'tqdm'):
        fake_tqdm = types.ModuleType('tqdm')
        fake_tqdm.tqdm = lambda it, **kw: it
        monkeypatch.setitem(sys.modules, 'tqdm', fake_tqdm)

    fake_pyrender = types.ModuleType('easymocap.visualize.pyrender_wrapper')
    fake_pyrender.plot_meshes = lambda vis, meshes, K, R, T, mode='image': vis

    fake_base = types.ModuleType('easymocap.datasets.base')
    fake_base.add_logo = lambda vis: vis

    fake_vis_base = types.ModuleType('easymocap.mytools.vis_base')
    fake_vis_base.merge = lambda vis: vis[0]
    fake_vis_base.plot_bbox = lambda *a, **kw: None

    fake_cam_utils = types.ModuleType('easymocap.mytools.camera_utils')
    fake_cam_utils.Undistort = types.SimpleNamespace(
        image=lambda vis, K, dist, sub=None: vis
    )

    class _FakeVisBase:
        def __init__(self, name='vis', scale=1.0, **kwargs):
            self.name = name
            self.scale = scale
            self.written = []

        def merge_and_write(self, vis):
            self.written.append(list(vis))

    fake_vis = types.ModuleType('myeasymocap.io.vis')
    fake_vis.VisBase = _FakeVisBase

    monkeypatch.setitem(
        sys.modules, 'easymocap.visualize', types.ModuleType('easymocap.visualize')
    )
    monkeypatch.setitem(
        sys.modules, 'easymocap.visualize.pyrender_wrapper', fake_pyrender
    )
    monkeypatch.setitem(
        sys.modules, 'easymocap.datasets', types.ModuleType('easymocap.datasets')
    )
    monkeypatch.setitem(sys.modules, 'easymocap.datasets.base', fake_base)
    monkeypatch.setitem(
        sys.modules, 'easymocap.mytools', types.ModuleType('easymocap.mytools')
    )
    monkeypatch.setitem(sys.modules, 'easymocap.mytools.vis_base', fake_vis_base)
    monkeypatch.setitem(sys.modules, 'easymocap.mytools.camera_utils', fake_cam_utils)
    monkeypatch.setitem(sys.modules, 'myeasymocap.io.vis', fake_vis)


def test_render_multiview_skips_out_of_range_view_list_indices(tmp_path, monkeypatch):
    _install_shims_if_needed(monkeypatch)
    sys.modules.pop('myeasymocap.io.vis3d', None)
    vis3d = importlib.import_module('myeasymocap.io.vis3d')

    import cv2
    import numpy as np

    cam0_img = tmp_path / 'cam0.jpg'
    cam1_img = tmp_path / 'cam1.jpg'
    cam0_img.write_bytes(b'x')
    cam1_img.write_bytes(b'x')

    monkeypatch.setattr(
        cv2,
        'imread',
        lambda p: np.zeros((4, 4, 3), dtype=np.uint8),
        raising=False,
    )
    monkeypatch.setattr(
        cv2, 'resize', lambda img, dsize, fx=1.0, fy=1.0: img, raising=False
    )

    renderer = vis3d.Render_multiview(view_list=[-1, 1, 0, 2])
    rendered_views = []
    monkeypatch.setattr(
        renderer,
        'merge_and_write',
        lambda ret: rendered_views.append(len(ret)),
    )

    k_mat = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]])
    cameras = {
        'K': [k_mat.copy(), k_mat.copy()],
        'R': [k_mat.copy(), k_mat.copy()],
        'T': [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        'dist': None,
    }
    vert = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = [[0, 1, 2]]

    renderer.render_frame([str(cam0_img), str(cam1_img)], vert, faces, cameras)
    assert rendered_views == [2]
