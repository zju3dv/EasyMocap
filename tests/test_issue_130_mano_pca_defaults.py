import importlib
import pickle
import sys
import types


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

    def reshape(self, *shape):
        flat = []

        def _flatten(x):
            if isinstance(x, (list, tuple)):
                for item in x:
                    _flatten(item)
            else:
                flat.append(x)

        _flatten(self)
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        if len(shape) == 2 and shape[0] == 1:
            return _FakeArray([flat])
        if len(shape) == 2 and shape[1] == -1:
            rows = shape[0]
            cols = len(flat) // rows
            return _FakeArray([flat[i * cols:(i + 1) * cols] for i in range(rows)])
        if len(shape) == 2 and shape[0] == -1:
            cols = shape[1]
            rows = len(flat) // cols
            return _FakeArray([flat[i * cols:(i + 1) * cols] for i in range(rows)])
        return _FakeArray(flat)

    @property
    def T(self):
        if self and isinstance(self[0], (list, _FakeArray)):
            rows = range(len(self))
            cols = range(len(self[0]))
            return _FakeArray([[self[r][c] for r in rows] for c in cols])
        return self

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            r, c = idx
            if isinstance(r, slice):
                rows = super().__getitem__(r)
            else:
                rows = [super().__getitem__(r)]
            if isinstance(c, slice):
                res = _FakeArray([row[c] for row in rows])
                return res if isinstance(r, slice) else res[0]
            res = _FakeArray([row[c] for row in rows])
            return res if isinstance(r, slice) else res[0]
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


class _FakeTensor:
    def __init__(self, data):
        self.data = _to_fake_array(data)

    @property
    def shape(self):
        return self.data.shape

    def to(self, device):
        return self

    def long(self):
        return self

    def __getitem__(self, idx):
        return _FakeTensor(self.data[idx])

    def __setitem__(self, idx, val):
        self.data[idx] = val


class _FakeModule:
    def __init__(self):
        pass

    def register_buffer(self, name, val):
        setattr(self, name, val)

    def to(self, device):
        return self


def _has_attr(mod_name, attr):
    try:
        mod = importlib.import_module(mod_name)
    except (ImportError, AttributeError):
        return False
    return hasattr(mod, attr)


def _install_shims_if_needed(monkeypatch):
    has_np = _has_attr('numpy', 'ndarray')
    has_torch = (
        has_np and _has_attr('torch', 'Tensor') and _has_attr('torch.nn', 'Module')
    )

    if not has_np:
        fake_np = types.ModuleType('numpy')
        fake_np.float32 = float
        fake_np.int64 = int
        fake_np.ndarray = list
        fake_np.array = lambda x, dtype=None: _to_fake_array(x, dtype=dtype)
        fake_np.reshape = lambda x, shape: _to_fake_array(x).reshape(*shape)
        fake_np.zeros = lambda shape, dtype=None: _FakeArray(
            [[0.0] * shape[1] for _ in range(shape[0])]
        )
        monkeypatch.setitem(sys.modules, 'numpy', fake_np)

    if not (has_np and has_torch):
        fake_torch = types.ModuleType('torch')
        fake_torch.float32 = 'float32'
        fake_torch.long = 'long'
        fake_torch.device = lambda name: name
        fake_torch.tensor = lambda data, dtype=None: _FakeTensor(data)
        fake_torch.Tensor = _FakeTensor

        fake_nn = types.ModuleType('torch.nn')
        fake_nn.Module = _FakeModule
        fake_torch.nn = fake_nn

        fake_lbs = types.ModuleType('easymocap.smplmodel.lbs')
        fake_lbs.batch_rodrigues = lambda x: x
        fake_lbs.lbs = lambda *args, **kwargs: (None, None)
        fake_lbs.dqs = lambda *args, **kwargs: (None, None)

        monkeypatch.setitem(sys.modules, 'torch', fake_torch)
        monkeypatch.setitem(sys.modules, 'torch.nn', fake_nn)
        monkeypatch.setitem(sys.modules, 'easymocap.smplmodel.lbs', fake_lbs)


def _make_mano_pkl(path, np_mod):
    data = {
        'f': [[0, 1, 2]],
        'J': [[0.0, 0.0, 0.0]],
        'J_regressor': [[1.0, 0.0, 0.0]],
        'v_template': [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        'weights': [[1.0], [1.0], [1.0]],
        'posedirs': [[[0.0] * 9] * 3 for _ in range(3)],
        'shapedirs': [[[0.0] * 10] * 3 for _ in range(3)],
        'kintree_table': [[0]],
        'hands_mean': np_mod.array([0.0] * 45),
        'hands_components': np_mod.array(
            [[float(i == j) for j in range(45)] for i in range(45)]
        ),
    }
    with open(path, 'wb') as f:
        pickle.dump(data, f)


def test_mano_smpllayer_defaults_without_pca_kwargs(tmp_path, monkeypatch):
    _install_shims_if_needed(monkeypatch)
    import numpy as np_mod

    sys.modules.pop('easymocap.smplmodel.body_model', None)
    body_model_mod = importlib.import_module('easymocap.smplmodel.body_model')

    pkl_path = tmp_path / 'MANO_LEFT.pkl'
    _make_mano_pkl(pkl_path, np_mod)

    model = body_model_mod.SMPLlayer(
        str(pkl_path),
        model_type='mano',
        gender='male',
        device='cpu',
        use_pose_blending=False,
        use_shape_blending=False,
        use_joints=False,
    )
    assert model.num_pca_comps == 6
    assert model.use_pca is True
    assert model.use_flat_mean is True
    assert model.NUM_POSES == 9


def test_smplh_smpllayer_defaults_without_pca_kwargs(tmp_path, monkeypatch):
    _install_shims_if_needed(monkeypatch)
    import numpy as np_mod

    sys.modules.pop('easymocap.smplmodel.body_model', None)
    body_model_mod = importlib.import_module('easymocap.smplmodel.body_model')

    smplh_pkl = tmp_path / 'SMPLH_MALE.pkl'
    _make_mano_pkl(smplh_pkl, np_mod)
    _make_mano_pkl(tmp_path / 'MANO_LEFT.pkl', np_mod)
    _make_mano_pkl(tmp_path / 'MANO_RIGHT.pkl', np_mod)

    model = body_model_mod.SMPLlayer(
        str(smplh_pkl),
        model_type='smplh',
        gender='male',
        device='cpu',
        use_pose_blending=False,
        use_shape_blending=False,
        use_joints=False,
        mano_path=str(tmp_path),
    )
    assert model.num_pca_comps == 6
    assert model.use_pca is True
    assert model.use_flat_mean is True
    assert model.NUM_POSES == 78


def test_mano_smpllayer_explicit_pca_kwargs_respected(tmp_path, monkeypatch):
    _install_shims_if_needed(monkeypatch)
    import numpy as np_mod

    sys.modules.pop('easymocap.smplmodel.body_model', None)
    body_model_mod = importlib.import_module('easymocap.smplmodel.body_model')

    pkl_path = tmp_path / 'MANO_RIGHT.pkl'
    _make_mano_pkl(pkl_path, np_mod)

    model = body_model_mod.SMPLlayer(
        str(pkl_path),
        model_type='mano',
        gender='male',
        device='cpu',
        use_pose_blending=False,
        use_shape_blending=False,
        use_joints=False,
        num_pca_comps=12,
        use_pca=False,
        use_flat_mean=False,
    )
    assert model.num_pca_comps == 12
    assert model.use_pca is False
    assert model.use_flat_mean is False
    assert model.NUM_POSES == 48
