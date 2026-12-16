"""Check the quantitative claims in the new and corrected examples."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from paraxial_wave_solver import SimulationConfig

EXAMPLES = Path(__file__).resolve().parents[2] / 'examples'


def _load(name: str) -> ModuleType:
  spec = importlib.util.spec_from_file_location(name, EXAMPLES / f'{name}.py')
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def test_implicit_example_converges(x64: None) -> None:
  _, cn, _, root = _load('implicit_propagation').benchmark()
  assert np.all(np.array(cn[:-1])/cn[1:] > 3.9)
  assert root[-1] < 1e-7
  assert np.all(np.diff(root) < 0)


def test_clear_diagnostics_compare_the_same_plane(
  x64: None,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  example = _load('turbulence_diagnostics')
  sim = SimulationConfig(128, 128, 5e-4, 5e-4, 0.25, 4, 632.8e-9, n0=1.33)
  monkeypatch.setattr(example, 'build_config', lambda: sim)
  history, _, _, _ = example.run(0.)
  assert history['overlap'].shape == (sim.nz+1,)
  assert history['overlap'] == pytest.approx(1., rel=1e-5, abs=1e-7)
  assert history['peak_ratio'] == pytest.approx(1., rel=1e-5, abs=1e-6)


def test_tilted_reference_has_paraxial_group_velocity(x64: None) -> None:
  example = _load('pml_comparison')
  sim = SimulationConfig(256, 128, 0.3, 0.3, 0.1, 10, 1., n0=1.2)
  from paraxial_wave_solver import centroid
  theta, z = 0.3, 10.
  field = example.get_tilted_gaussian_analytical(sim, 3., theta, z)
  x, _ = centroid(field, sim)
  assert float(x) == pytest.approx(35 + z*np.sin(theta), abs=1e-7)


def test_etdrk4_example_converges(x64: None) -> None:
  _, errors = _load('etdrk4_convergence').benchmark()
  for name, order in (('etdrk4', 4), ('split_step', 2)):
    values = errors[name]
    rates = np.log2(np.array(values[:-1])/values[1:])
    assert np.all(rates > order-.2), (name, values, rates)


def test_etdrk4_notebook_executes(
  x64: None,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Run notebook cells in order, including their convergence assertions."""
  import matplotlib.pyplot as plt

  monkeypatch.chdir(EXAMPLES)
  monkeypatch.syspath_prepend(str(EXAMPLES))
  monkeypatch.setattr(plt, 'show', lambda: None)
  notebook = json.loads((EXAMPLES / 'etdrk4_convergence.ipynb').read_text())
  namespace = {'__name__': '__main__'}
  try:
    for cell in notebook['cells']:
      if cell['cell_type'] == 'code':
        code = compile(''.join(cell['source']), 'etdrk4_notebook', 'exec')
        exec(code, namespace)
    assert namespace['rates']['etdrk4'] == pytest.approx(4, abs=.2)
  finally:
    plt.close('all')


@pytest.mark.parametrize('name', ['implicit_tuning', 'stage_preconditioning'])
def test_acceleration_examples(
  name: str,
  x64: None,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.syspath_prepend(str(EXAMPLES))
  rows = _load(name).study(n=4, counts=(4,))
  assert rows
  assert all(row['finite'] and row['relative_error'] < .1 for row in rows)
  assert all(row['median_seconds'] > 0 for row in rows)


@pytest.mark.parametrize('n0', [1., 1.33])
@pytest.mark.parametrize('ny,dy', [(512, .1), (256, .2)])
def test_aperture_reference_matches_propagation(
  n0: float,
  ny: int,
  dy: float,
  x64: None,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The Fresnel reference holds for any background index and grid shape."""
  import paraxial_wave_solver as pws

  monkeypatch.syspath_prepend(str(EXAMPLES))
  reference = _load('aperture_diffraction').get_square_aperture_analytical
  sim = SimulationConfig(512, ny, .1, dy, 10., 1, 1., n0=n0)
  solver = pws.ParaxialWaveSolver(
    sim, pws.SolverConfig(method='spectral', stepper='split_step'),
    pws.PMLConfig(0, 0),
  )
  psi, _ = solver.solve(reference(sim, 10., 0., smooth_sigma=.5),
                        return_history=False)
  exact = reference(sim, 10., sim.lz, smooth_sigma=.5)
  # The residual is the periodic wrap-around of the diffracted tails.
  assert np.linalg.norm(psi-exact)/np.linalg.norm(exact) < 3e-3


@pytest.mark.parametrize('coeffs', [[1., 0., 1., 1.], [.3, -2., 0., .5j]])
def test_superposition_carries_the_requested_power(
  coeffs: list[complex],
  x64: None,
) -> None:
  """The combined beam, not each mode, carries the requested power."""
  from paraxial_wave_solver import overlap, total_power

  example = _load('turbulence_propagation')
  sim = SimulationConfig(256, 256, 2e-4, 2e-4, .025, 100, 632.8e-9, n0=1.33)
  beam = example.initialize_laguerre(coeffs, sim, 3e-3, 2e-3)
  for z in (0., sim.lz):
    assert total_power(beam(z), sim) == pytest.approx(2e-3, rel=1e-5)
  # Rescaling the power leaves the relative mode content alone.
  doubled = example.initialize_laguerre(coeffs, sim, 3e-3, 4e-3)
  assert overlap(beam(0.), doubled(0.)) == pytest.approx(1., abs=1e-12)
  with pytest.raises(ValueError, match='nonzero'):
    example.initialize_laguerre([0.]*4, sim, 3e-3, 2e-3)
