"""Validate benchmark references and selection.

Hardware-dependent timings are deliberately not tested.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
  'solver_benchmarks', Path(__file__).resolve().parents[2]
  / 'examples' / 'solver_benchmarks.py',
)
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


def test_refinement_and_measurements(x64: None) -> None:
  rows = benchmark.run_case(counts=(4, 8, 16), steppers=('etdrk4',), repeats=1)
  errors = [r['relative_error'] for r in rows]
  assert np.all(np.log2(np.array(errors[:-1])/errors[1:]) > 3.7), errors
  assert all(
    r['median_seconds'] > 0 and r['compile_seconds'] > 0 for r in rows
  )
  assert [r['fft_calls'] for r in rows] == [34, 66, 130]
  assert all(r['temp_bytes'] is None or r['temp_bytes'] >= 0 for r in rows)
  assert benchmark.matched_accuracy(rows, 1e-3)[0]['reached']
  assert not benchmark.matched_accuracy(rows, 1e-20)[0]['reached']


@pytest.mark.parametrize('case', benchmark.CASES)
def test_reference_is_finite_and_absorption_passive(
  case: str,
  x64: None,
) -> None:
  _, initial, _, exact = benchmark.problem(case)
  assert np.all(np.isfinite(exact))
  if case in ('absorption', 'near_cutoff'):
    assert np.linalg.norm(exact) < np.linalg.norm(initial)
  else:
    assert np.linalg.norm(exact) == pytest.approx(
      np.linalg.norm(initial), rel=1e-11
    )


def test_incompatible_physics_rejected(x64: None) -> None:
  with pytest.raises(ValueError, match='model'):
    benchmark.run_case('kerr', steppers=('pade',))


def test_magnus_action_counts_and_accuracy(x64: None) -> None:
  fixed = benchmark.run_case(counts=(8,), steppers=('magnus4',), repeats=1,
                             exponential_backend='fixed_taylor')[0]
  adaptive = benchmark.run_case(counts=(8,), steppers=('magnus4',), repeats=1)[
    0
  ]
  assert fixed['fft_calls'] == 8*2*24*2
  assert adaptive['fft_calls'] < fixed['fft_calls']
  assert adaptive['relative_error'] == pytest.approx(
    fixed['relative_error'], rel=0, abs=1e-12,
  )


@pytest.mark.parametrize('case', ['smooth', 'absorption', 'kerr'])
def test_reduced_reference_matches_full_2d(case: str, x64: None) -> None:
  from scipy.integrate import solve_ivp

  sim, initial, medium, exact = benchmark.problem(case)
  q = 2*np.pi*np.fft.fftfreq(sim.nx, d=sim.dx)
  symbol = -(q[:, None]**2+q[None, :]**2)

  def rhs(z: float, flat: np.ndarray) -> np.ndarray:
    field = flat.reshape(initial.shape)
    lap = np.fft.ifft2(symbol*np.fft.fft2(field))
    return (1j*lap/(2*sim.k)+1j*sim.k0*(medium*np.cos(z)
            + sim.n2*np.abs(field)**2)*field).ravel()

  ref = solve_ivp(rhs, (0., sim.lz), initial.ravel(), method='DOP853',
                  rtol=2e-13, atol=2e-14)
  assert ref.success, ref.message
  assert exact.ravel() == pytest.approx(ref.y[:, -1], rel=2e-12, abs=2e-12)
