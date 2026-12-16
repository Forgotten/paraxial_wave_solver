"""Solver-boundary checks: configuration, field, precision, coordinates.

Each rejected case previously returned a plausible but wrong field, or failed
inside JAX with an unrelated message. Controls next to each rejection verify
that neighbouring valid input is still accepted.
"""

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest

import paraxial_wave_solver as pws

NO_PML = pws.PMLConfig(width_x=0, width_y=0)
GRID = dict(nx=8, ny=8, dx=1., dy=1., dz=.1, nz=2, wavelength=1.)
STEPPERS = ('rk4', 'split_step', 'crank_nicolson', 'pade', 'etdrk4',
            'magnus4', 'lanczos', 'gauss4', 'radau5')


def _solver(
  stepper: str,
  delta_n_fn: Callable[..., jax.Array] | None = None,
  **grid: int,
) -> pws.ParaxialWaveSolver:
  propagator = 'helmholtz' if stepper in ('pade', 'lanczos') else 'paraxial'
  return pws.ParaxialWaveSolver(
    pws.SimulationConfig(**{**GRID, **grid}),
    pws.SolverConfig('spectral', stepper=stepper, propagator=propagator),
    NO_PML, delta_n_fn,
  )


def _bump() -> jax.Array:
  x = jnp.arange(8.)
  return jnp.exp(-((x[:, None]-3)**2+(x[None]-4)**2)/4)


# ---------------------------------------------------------------------------
# Configuration values.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('value', [math.inf, math.nan, 1j])
@pytest.mark.parametrize('name', ['dx', 'dy', 'dz', 'wavelength', 'n0', 'n2'])
def test_simulation_config_requires_finite_real_values(
  name: str,
  value: complex,
) -> None:
  with pytest.raises(ValueError, match=name):
    pws.SimulationConfig(**{**GRID, name: value})


def test_both_signs_of_the_kerr_coefficient_are_valid() -> None:
  for n2 in (-.1, 0, .1, jnp.asarray(.1)):
    assert pws.SimulationConfig(**GRID, n2=n2).n2 == n2


@pytest.mark.parametrize('strength', [math.inf, math.nan, 1j])
def test_pml_strength_must_be_finite_and_real(strength: complex) -> None:
  # NaN used to fail the test strength > 0 and silently disable absorption.
  with pytest.raises(ValueError, match='strength'):
    pws.PMLConfig(2, 2, strength=strength)


# ---------------------------------------------------------------------------
# Field shape and precision.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('shape', [(4, 6), (2, 8, 8), (8,), (8, 1), ()])
@pytest.mark.parametrize('method', ['finite_difference', 'spectral'])
def test_fixed_step_solve_rejects_other_field_shapes(
  method: str,
  shape: tuple[int, ...],
) -> None:
  solver = pws.ParaxialWaveSolver(
    pws.SimulationConfig(**GRID), pws.SolverConfig(method), NO_PML)
  with pytest.raises(ValueError, match='transverse grid'):
    solver.solve(jnp.ones(shape, complex))


def test_vmapped_batch_keeps_fields_independent() -> None:
  solver = _solver('rk4')
  psi = _bump().astype(complex)
  batch = jnp.stack([psi, jnp.zeros_like(psi)])
  out, _ = jax.vmap(lambda p: solver.solve(p, return_history=False))(batch)
  single, _ = solver.solve(psi, return_history=False)
  assert out[0] == pytest.approx(single, abs=1e-6)
  assert jnp.all(out[1] == 0)


@pytest.mark.parametrize('stepper', STEPPERS)
def test_fields_are_promoted_to_the_active_precision(
  x64: None,
  stepper: str,
) -> None:
  solver = _solver(stepper)
  reference, _ = solver.solve(_bump().astype(complex), return_history=False)
  for dtype in ('complex64', 'float64', 'float32'):
    out, history = solver.solve(_bump().astype(dtype))
    assert out.dtype == history.dtype == jnp.complex128
    assert out == pytest.approx(reference, abs=1e-6)


def test_adaptive_solve_promotes_single_precision_input(x64: None) -> None:
  result = _solver('rk4').solve_adaptive(_bump().astype('complex64'))
  assert result.field.dtype == jnp.complex128


def test_gradient_with_respect_to_a_single_precision_field(x64: None) -> None:
  solver = _solver('rk4')

  def power(psi: jax.Array) -> jax.Array:
    out, _ = solver.solve(psi, return_history=False)
    return jnp.sum(jnp.abs(out)**2)

  psi = _bump().astype('float32')
  gradient = jax.grad(power)(psi)
  assert gradient.dtype == jnp.float32
  # The march is unitary up to its RK4 error, so the gradient is 2 * psi.
  assert gradient == pytest.approx(2*psi, abs=1e-4)


# ---------------------------------------------------------------------------
# Resolution of the propagation coordinate in float32.
# ---------------------------------------------------------------------------

FAR = 1e8


def _ramp(z: jax.Array, _: None) -> jax.Array:
  # Accumulates the phase k0 * .05 = pi / 10 over a unit range from FAR.
  return .1*(z-FAR)


def _uniform(_: jax.Array, value: None) -> float:
  return .05 if value is None else value


def test_unresolved_coordinates_are_rejected_in_fixed_steps() -> None:
  psi = jnp.ones((8, 8), jnp.complex64)
  with pytest.raises(ValueError, match='enable_x64'):
    _solver('split_step', _ramp, nz=10).solve(psi, z_0=FAR)


def test_unresolved_coordinates_are_rejected_in_adaptive_steps() -> None:
  psi = jnp.ones((8, 8), jnp.complex64)
  solver = _solver('split_step', _ramp, nz=10)
  with pytest.raises(ValueError, match='enable_x64'):
    solver.solve_adaptive(psi, FAR+1, z_0=FAR)


def test_float64_resolves_the_same_distant_coordinates(x64: None) -> None:
  psi = jnp.ones((8, 8), complex)
  solver = _solver('split_step', _ramp, nz=10)
  expected = complex(math.cos(math.pi/10), math.sin(math.pi/10))
  fixed, _ = solver.solve(psi, z_0=FAR, return_history=False)
  adaptive = solver.solve_adaptive(psi, FAR+1, z_0=FAR).field
  assert fixed[0, 0] == pytest.approx(expected, abs=1e-6)
  assert adaptive[0, 0] == pytest.approx(expected, abs=1e-6)


def test_traced_coordinates_return_nans_when_unresolved() -> None:
  psi = jnp.ones((8, 8), jnp.complex64)
  solver = _solver('split_step', lambda z, _: .1*z, nz=10)
  run = jax.vmap(lambda z: solver.solve(psi, z_0=z, return_history=False)[0])
  near, far = run(jnp.array([0., FAR]))
  assert jnp.all(jnp.isfinite(near))
  assert jnp.all(jnp.isnan(far))


@pytest.mark.parametrize('delta_n_fn', [None, _uniform])
def test_media_without_range_dependence_accept_any_origin(
  delta_n_fn: Callable[..., jax.Array] | None,
) -> None:
  psi = jnp.ones((8, 8), jnp.complex64)
  solver = _solver('split_step', delta_n_fn, nz=10)
  near, _ = solver.solve(psi, return_history=False)
  far, _ = solver.solve(psi, z_0=FAR, return_history=False)
  adaptive = solver.solve_adaptive(psi, FAR+1, z_0=FAR).field
  assert jnp.all(far == near)
  assert adaptive == pytest.approx(near, abs=1e-5)


def test_adaptive_float32_accepts_closely_spaced_output_planes() -> None:
  # The step onto the second plane is shorter than the coordinate spacing.
  # It must neither raise nor shrink the steps that follow it.
  psi = jnp.ones((8, 8), jnp.complex64)
  solver = _solver('split_step', lambda z, _: .01*z, nz=20)
  config = pws.AdaptiveConfig(rtol=1e-3, atol=1e-3)
  plain = solver.solve_adaptive(psi, config=config)
  planes = solver.solve_adaptive(psi, config=config, save_z=[1., 1.+1e-9])
  assert planes.history.shape == (3, 8, 8)
  assert planes.accepted <= plain.accepted+3
