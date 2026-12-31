from __future__ import annotations

import importlib.util
import os
import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from prolix.visualization import viewer as real_viewer

_SAMPLE_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 50.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  N   GLY A   2       3.310   1.520   0.000  1.00  0.00           N
ATOM      5  CA  GLY A   2       3.960   2.820   0.000  1.00 60.00           C
END
"""

_VIEWER_PATH = os.path.abspath(
  os.path.join(os.path.dirname(__file__), "..", "src", "prolix", "visualization", "viewer.py")
)


class _StrictPy2DmolView:
  """Mock matching the real py2Dmol.view contract (no py3Dmol methods)."""

  def __init__(self, *args, **kwargs):
    if "height" in kwargs:
      raise TypeError("view.__init__() got an unexpected keyword argument 'height'")
    self.config = dict(kwargs)
    self.objects: list[dict] = []
    self.add_pdb_calls: list[tuple[tuple, dict]] = []
    self.add_calls: list[tuple[tuple, dict]] = []

  def add_pdb(self, filepath, *args, **kwargs):
    self.add_pdb_calls.append(((filepath, *args), dict(kwargs)))
    with open(filepath) as f:
      content = f.read()
    n_models = max(1, content.count("MODEL"))
    self.objects.append({"name": kwargs.get("name", "0"), "frames": [{}] * n_models})

  def add(self, *args, **kwargs):
    self.add_calls.append((args, dict(kwargs)))

  def new_obj(self, name=None):
    self.objects.append({"name": name or str(len(self.objects)), "frames": []})

  def clear(self):
    self.objects = []

  def show(self):
    pass


@pytest.fixture
def mock_viewer_module():
  """Load prolix.visualization.viewer with a strict py2Dmol.view mock."""
  mock_py2dmol = types.ModuleType("py2Dmol")
  mock_py2dmol.view = MagicMock(side_effect=_StrictPy2DmolView)

  mock_traj_mod = types.ModuleType("prolix.visualization.trajectory")
  mock_traj_mod.TrajectoryReader = MagicMock()

  parent_pkg = types.ModuleType("prolix.visualization")
  parent_pkg.__path__ = [os.path.dirname(_VIEWER_PATH)]
  parent_pkg.trajectory = mock_traj_mod

  with patch.dict(
    sys.modules,
    {
      "py2Dmol": mock_py2dmol,
      "prolix.visualization": parent_pkg,
      "prolix.visualization.trajectory": mock_traj_mod,
    },
  ):
    spec = importlib.util.spec_from_file_location("prolix.visualization.viewer", _VIEWER_PATH)
    if spec is None or spec.loader is None:
      raise ImportError(f"Could not find viewer.py at {_VIEWER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod, mock_py2dmol


def test_view_structure_uses_py2dmol_add_pdb(mock_viewer_module, tmp_path):
  viewer, mock_py2dmol = mock_viewer_module
  pdb_file = tmp_path / "sample.pdb"
  pdb_file.write_text(_SAMPLE_PDB)

  view = viewer.view_structure(str(pdb_file))

  assert mock_py2dmol.view.called
  assert len(view.add_pdb_calls) == 1
  assert view.add_pdb_calls[0][0][0] == str(pdb_file)


def test_view_trajectory_uses_py2dmol_add_pdb(mock_viewer_module, tmp_path):
  viewer, mock_py2dmol = mock_viewer_module
  pdb_file = tmp_path / "sample.pdb"
  pdb_file.write_text(_SAMPLE_PDB)

  coords = np.zeros((4, 5, 3), dtype=np.float32)
  coords[:, 1, 0] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
  coords[:, 4, 0] = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)

  mock_reader = MagicMock()
  mock_reader.get_positions.return_value = coords

  view = viewer.view_trajectory(mock_reader, str(pdb_file), stride=2)

  assert mock_py2dmol.view.called
  assert len(view.add_pdb_calls) == 1
  assert view.config.get("autoplay") is True
  # Stride 2 over 4 frames yields 2 frames in the multi-model PDB
  assert len(view.objects) == 1
  assert len(view.objects[0]["frames"]) == 2
  # Temp PDB passed to add_pdb should be cleaned up afterwards
  tmp_pdb_path = view.add_pdb_calls[0][0][0]
  assert not os.path.exists(tmp_pdb_path)


def test_require_py2dmol_raises_when_missing(monkeypatch):
  monkeypatch.setattr(real_viewer, "py2Dmol", None)
  with pytest.raises(ImportError, match="py2Dmol is required"):
    real_viewer.view_structure("dummy.pdb")
  with pytest.raises(ImportError, match="py2Dmol is required"):
    real_viewer.view_trajectory(MagicMock(), "dummy.pdb")


class TestRealPy2DmolViewer:
  """Integration tests against the real installed py2Dmol package."""

  @pytest.fixture(autouse=True)
  def _require_real_py2dmol(self):
    self.py2Dmol = pytest.importorskip("py2Dmol", reason="py2Dmol not installed")

  def test_py2dmol_has_no_py3dmol_methods(self):
    v = self.py2Dmol.view()
    assert not hasattr(v, "addModel")
    assert not hasattr(v, "addModelsAsFrames")
    assert not hasattr(v, "setStyle")
    assert hasattr(v, "add_pdb")
    assert hasattr(v, "add")

  def test_view_structure_real_py2dmol(self, tmp_path):
    pdb_file = tmp_path / "ala_gly.pdb"
    pdb_file.write_text(_SAMPLE_PDB)

    v = real_viewer.view_structure(str(pdb_file))

    assert isinstance(v, self.py2Dmol.view)
    assert len(v.objects) == 1
    assert len(v.objects[0]["frames"]) == 1
    # ALA CA and GLY CA -> 2 positions
    assert len(v.objects[0]["frames"][0]["coords"]) == 2

  def test_view_trajectory_real_py2dmol(self, tmp_path):
    pdb_file = tmp_path / "ala_gly.pdb"
    pdb_file.write_text(_SAMPLE_PDB)

    base = np.array(
      [
        [0.0, 0.0, 0.0],
        [1.458, 0.0, 0.0],
        [2.009, 1.420, 0.0],
        [3.310, 1.520, 0.0],
        [3.960, 2.820, 0.0],
      ],
      dtype=np.float32,
    )
    traj_coords = np.stack([base + i for i in range(6)], axis=0)

    mock_reader = MagicMock()
    mock_reader.get_positions.return_value = traj_coords

    v = real_viewer.view_trajectory(mock_reader, str(pdb_file), stride=2)

    assert isinstance(v, self.py2Dmol.view)
    assert v.config.get("autoplay") is True
    assert len(v.objects) == 1
    # 6 frames with stride=2 -> 3 frames
    assert len(v.objects[0]["frames"]) == 3
    assert len(v.objects[0]["frames"][0]["coords"]) == 2
