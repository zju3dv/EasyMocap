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
    fake_bpy = types.ModuleType('bpy')
    fake_mathutils = types.ModuleType('mathutils')
    for name in ('Matrix', 'Vector', 'Quaternion', 'Euler'):
        setattr(fake_mathutils, name, object)
    monkeypatch.setitem(sys.modules, 'bpy', fake_bpy)
    monkeypatch.setitem(sys.modules, 'mathutils', fake_mathutils)

    if _has_working_numpy():
        return

    class _FakeArray:
        def __init__(self, data):
            self.data = data

        @property
        def shape(self):
            if not isinstance(self.data, list):
                return ()
            if not self.data:
                return (0,)
            if isinstance(self.data[0], list):
                return (len(self.data), len(self.data[0]))
            return (len(self.data),)

        @property
        def T(self):
            if len(self.shape) == 2:
                r, c = self.shape
                return _FakeArray(
                    [[self.data[i][j] for i in range(r)] for j in range(c)]
                )
            return self

        def reshape(self, rows, cols):
            flat = []
            if len(self.shape) == 2:
                for row in self.data:
                    flat.extend(row)
            else:
                flat = list(self.data)
            return _FakeArray(
                [flat[i * cols:(i + 1) * cols] for i in range(rows)]
            )

        def ravel(self):
            if len(self.shape) == 2:
                return _FakeArray([v for row in self.data for v in row])
            return _FakeArray(list(self.data))

        def __getitem__(self, idx):
            if isinstance(idx, tuple):
                r, c = idx
                rows = self.data if isinstance(r, slice) else [self.data[r]]
                if isinstance(c, slice):
                    out = [row[c] for row in rows]
                    if isinstance(r, slice):
                        return _FakeArray(out)
                    return _FakeArray(out[0])
                out = [row[c] for row in rows]
                return _FakeArray(out) if isinstance(r, slice) else out[0]
            val = self.data[idx]
            if isinstance(val, list):
                return _FakeArray(val)
            return val

        def __iter__(self):
            for item in self.data:
                yield _FakeArray(item) if isinstance(item, list) else item

        def __neg__(self):
            if isinstance(self.data[0], list):
                return _FakeArray([[-v for v in row] for row in self.data])
            return _FakeArray([-v for v in self.data])

        def __truediv__(self, scalar):
            if isinstance(self.data[0], list):
                return _FakeArray([[v / scalar for v in row] for row in self.data])
            return _FakeArray([v / scalar for v in self.data])

        def __mul__(self, other):
            return self.__rmul__(other)

        def __rmul__(self, scalar):
            return _FakeArray([[scalar * v for v in row] for row in self.data])

        def __add__(self, other):
            return _FakeArray(
                [
                    [self.data[i][j] + other.data[i][j] for j in range(3)]
                    for i in range(3)
                ]
            )

        def dot(self, other):
            if len(self.shape) == 1 and len(other.shape) == 1:
                return sum(a * b for a, b in zip(self.data, other.data))
            r, k = self.shape
            _, c = other.shape
            return _FakeArray(
                [
                    [
                        sum(self.data[i][m] * other.data[m][j] for m in range(k))
                        for j in range(c)
                    ]
                    for i in range(r)
                ]
            )

    def _to_plain(x):
        if isinstance(x, _FakeArray):
            return _to_plain(x.data)
        if isinstance(x, list):
            return [_to_plain(v) for v in x]
        return x

    def _shape_signature(seq):
        if not isinstance(seq, list):
            return ()
        if not seq:
            return (0,)
        sub = [_shape_signature(el) for el in seq]
        if any(s != sub[0] for s in sub):
            raise ValueError('setting an array element with a sequence.')
        return (len(seq),) + sub[0]

    def _asarray(obj, dtype=None):
        if isinstance(obj, _FakeArray):
            return obj
        plain = _to_plain(obj)
        _shape_signature(plain)
        return _FakeArray(plain)

    def _norm(v):
        flat = v.ravel() if hasattr(v, 'ravel') else v
        return math.sqrt(sum(float(x) ** 2 for x in flat))

    fake_np = types.ModuleType('numpy')
    fake_np.ndarray = _FakeArray
    fake_np.pi = math.pi
    fake_np.cos = math.cos
    fake_np.sin = math.sin
    fake_np.asarray = _asarray
    fake_np.array = _asarray
    fake_np.eye = lambda n: _FakeArray(
        [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    )
    fake_np.zeros = lambda n: _FakeArray([0.0] * n)
    fake_np.linalg = types.SimpleNamespace(norm=_norm)
    monkeypatch.setitem(sys.modules, 'numpy', fake_np)


def _load_convert2bvh():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script_path = os.path.join(repo_root, 'scripts', 'postprocess', 'convert2bvh.py')
    spec = importlib.util.spec_from_file_location('convert2bvh_under_test', script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rodrigues_nonzero_rotvec_and_zero_rotvec(monkeypatch):
    _install_shims_if_needed(monkeypatch)
    import numpy as np

    mod = _load_convert2bvh()

    expected_z_90 = [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    for rot_input in (
        np.asarray([0.0, 0.0, math.pi / 2.0]),
        [0.0, 0.0, math.pi / 2.0],
        np.asarray([0.0, 0.0, math.pi / 2.0]).reshape(3, 1),
    ):
        rot_z_90 = mod.Rodrigues(rot_input)
        assert rot_z_90.shape == (3, 3)
        for i in range(3):
            for j in range(3):
                assert abs(rot_z_90[i][j] - expected_z_90[i][j]) < 1e-6

    rot_zero = mod.Rodrigues(np.zeros(3))
    assert rot_zero.shape == (3, 3)
    for i in range(3):
        for j in range(3):
            assert abs(rot_zero[i][j] - (1.0 if i == j else 0.0)) < 1e-6
