"""Adaptive local control, endpoint handling, and tolerance convergence."""

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import paraxial_wave_solver as pws
from paraxial_wave_solver.tests.reference_solutions import (
  checked_solve_ivp as solve_ivp,
)


def solver(stepper: str = 'etdrk4', **kwargs: Any) -> pws.ParaxialWaveSolver:
  sim = pws.SimulationConfig(6, 6, 1., 1., .8, 2, 1., **kwargs)
  return pws.ParaxialWaveSolver(
    sim, pws.SolverConfig(method='spectral', stepper=stepper),
    pws.PMLConfig(0, 0, 0.), lambda z, m: m*(1+jnp.sin(z)),
  )


def test_rejections_outputs_and_nonzero_origin(x64: None) -> None:
  obj = solver()
  result = obj.solve_adaptive(
    jnp.ones((6, 6), dtype=complex), 2., z_0=.3, medium=.6,
    save_z=[.3, .7, 1.1], config=pws.AdaptiveConfig(rtol=1e-9, atol=1e-11),
    params={'k0': 3.},
  )
  exact = np.exp(3j*.6*(result.z-.3 + np.cos(.3)-np.cos(result.z)))
  assert result.history[:, 0, 0] == pytest.approx(exact, rel=1e-7, abs=2e-7)
  assert result.z == pytest.approx([.3, .7, 1.1, 2.], rel=0, abs=0)
  assert result.rejected > 0
  assert result.accepted == len(result.step_sizes)
  assert sum(result.step_sizes) == pytest.approx(1.7)
  assert result.field == pytest.approx(result.history[-1], rel=0, abs=0)


@pytest.mark.parametrize('stepper', ['etdrk4', 'rk4', 'magnus4', 'gauss4',
                                    'radau5', 'split_step', 'crank_nicolson'])
def test_tolerance_convergence_against_independent_ode(
  stepper: str,
  x64: None,
) -> None:
  obj = solver(stepper)
  n = 6
  x = np.arange(n)[:, None]
  medium = np.broadcast_to(.2*np.cos(2*np.pi*x/n), (n, n))
  initial = np.broadcast_to(1+.2*np.sin(2*np.pi*x/n), (n, n)).astype(complex)
  q = 2*np.pi*np.fft.fftfreq(n)
  symbol = -(q[:, None]**2+q[None, :]**2)

  def rhs(z: float, u: np.ndarray) -> np.ndarray:
    field = u.reshape(n, n)
    return (1j*np.fft.ifft2(symbol*np.fft.fft2(field))/(4*np.pi)
            + 2j*np.pi*medium*(1+np.sin(z))*field).ravel()

  reference_result = solve_ivp(rhs, (0, 1.6), initial.ravel(), method='DOP853',
                  rtol=2e-13, atol=2e-14)
  ref = reference_result.y[:, -1]
  errors, counts = [], []
  for tol in (1e-3, 1e-5, 1e-7):
    result = obj.solve_adaptive(
      jnp.asarray(initial), medium=jnp.asarray(medium),
      config=pws.AdaptiveConfig(rtol=tol, atol=tol*.01),
    )
    errors.append(np.linalg.norm(np.asarray(result.field).ravel()-ref)
                  / np.linalg.norm(ref))
    counts.append(result.accepted)
  assert min(errors) > 100*reference_result.relative_uncertainty
  assert np.all(np.diff(errors) < 0), errors
  assert errors[-1] < errors[0]/30, errors
  assert counts[-1] > counts[0], counts


def test_zero_field_and_step_bound(x64: None) -> None:
  result = solver().solve_adaptive(
    jnp.zeros((6, 6), dtype=complex), .31, medium=.1,
    config=pws.AdaptiveConfig(max_step=.1),
  )
  assert result.field == pytest.approx(0, rel=0, abs=0)
  assert np.all(result.step_sizes <= .1)
  assert result.rejected == 0
  assert result.z[-1] == .31


@pytest.mark.parametrize('kwargs', [dict(rtol=0), dict(atol=float('nan')),
                                   dict(max_step=0), dict(max_steps=0),
                                   dict(safety=1)])
def test_invalid_controls(kwargs: dict[str, Any]) -> None:
  with pytest.raises(ValueError):
    pws.AdaptiveConfig(**kwargs)


def test_failure_limits_and_invalid_planes(x64: None) -> None:
  obj = solver()
  psi = jnp.ones((6, 6), dtype=complex)
  with pytest.raises(RuntimeError, match='min_step'):
    obj.solve_adaptive(psi, medium=1.,
                       config=pws.AdaptiveConfig(min_step=.8, rtol=1e-12))
  with pytest.raises(RuntimeError, match='step count'):
    obj.solve_adaptive(psi, medium=1., config=pws.AdaptiveConfig(max_steps=1))
  for planes in ([.2, .1], [2.], [float('nan')]):
    with pytest.raises(ValueError, match='save_z'):
      obj.solve_adaptive(psi, medium=0., save_z=planes)
  with pytest.raises(ValueError, match='params'):
    obj.solve_adaptive(psi, params={'dz': .1})
