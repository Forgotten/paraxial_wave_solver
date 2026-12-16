"""Conformance of every stepper against shared, independent references.

Each stepper arrived with its own convergence test against its own
reference. The tests here run all of them against the same references,
built from numpy and scipy alone, so that a stepper which is internally
consistent but integrates a different equation cannot pass.

The grid is deliberately non-square and anisotropic, with nx != ny and
dx != dy, and the background index is n0 = 1.33 rather than one. Square
grids hide transposed axes, and n0 = 1 hides any use of k0 where
k = k0 * n0 belongs. The medium varies along x, y and z so that it
commutes with neither the Laplacian nor itself at different planes.
"""

import dataclasses
import functools
import warnings
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
from jax.typing import DTypeLike
from scipy.integrate import solve_ivp

import paraxial_wave_solver as pws

N0 = 1.33
WAVELENGTH = 1.0
LENGTH = 1.2
DX, DY = 0.9, 1.3
REFERENCE_RTOL = 1e-13

PARAXIAL = [
  ('rk4', 4),
  ('split_step', 2),
  ('crank_nicolson', 2),
  ('etdrk4', 4),
  ('magnus4', 4),
  ('gauss4', 4),
  ('radau5', 5),
]
FULL_INDEX = ['lanczos', 'pade']
ALL_STEPPERS = [name for name, _ in PARAXIAL] + FULL_INDEX

# Steppers whose stability function satisfies R(w) R(-w) = 1, so that a
# step applied to the conjugated output undoes the original step.
SYMMETRIC = ['split_step', 'crank_nicolson', 'magnus4', 'gauss4', 'lanczos']

NO_PML = pws.PMLConfig(0, 0, 0.0)


def _grid(nx: int = 6, ny: int = 4, nz: int = 8) -> pws.SimulationConfig:
  return pws.SimulationConfig(
    nx=nx, ny=ny, dx=DX, dy=DY, dz=LENGTH / nz, nz=nz,
    wavelength=WAVELENGTH, n0=N0,
  )


def _coordinates(
  nx: int,
  ny: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
  x = np.arange(nx)[:, None] * DX
  y = np.arange(ny)[None, :] * DY
  return x, y, nx * DX, ny * DY


def _medium(nx: int = 6, ny: int = 4) -> np.ndarray:
  """Returns a real index amplitude that is asymmetric in x and y."""
  x, y, lx, ly = _coordinates(nx, ny)
  return (0.05 * np.cos(2 * np.pi * x / lx)
          + 0.03 * np.sin(2 * np.pi * y / ly)
          + 0.02 * np.cos(2 * np.pi * (x / lx + 2 * y / ly)))


def _initial_field(nx: int = 6, ny: int = 4) -> np.ndarray:
  x, y, lx, ly = _coordinates(nx, ny)
  return ((1 + 0.3 * np.cos(2 * np.pi * x / lx)
           + 0.2j * np.sin(2 * np.pi * y / ly)
           + 0.1 * np.exp(2j * np.pi * (x / lx - y / ly)))
          * np.ones((nx, ny)))


def _random_field(seed: int, nx: int = 6, ny: int = 4) -> jax.Array:
  rng = np.random.default_rng(seed)
  return jnp.asarray(rng.normal(size=(nx, ny))
                     + 1j * rng.normal(size=(nx, ny)))


def _laplacian_matrix(nx: int, ny: int) -> np.ndarray:
  """Returns the dense spectral Laplacian, built with numpy alone."""
  kx = 2 * np.pi * np.fft.fftfreq(nx, DX)[:, None]
  ky = 2 * np.pi * np.fft.fftfreq(ny, DY)[None, :]
  symbol = -(kx**2 + ky**2)
  basis = np.eye(nx * ny).reshape(-1, nx, ny)
  columns = [np.fft.ifft2(symbol * np.fft.fft2(v)).ravel() for v in basis]
  return np.stack(columns, axis=1).real


@functools.cache
def _paraxial_reference(nx: int, ny: int, absorption: complex) -> np.ndarray:
  """Integrates the semidiscrete paraxial equation with DOP853.

  The right-hand side is the documented equation,
  dpsi/dz = (i / (2 k)) L psi + i k0 delta_n(z) psi, with
  delta_n(z) = A cos(2 z) + absorption.
  """
  laplacian = _laplacian_matrix(nx, ny)
  amplitude = _medium(nx, ny).ravel()
  k0 = 2 * np.pi / WAVELENGTH
  k = k0 * N0

  def rhs(z: float, field: np.ndarray) -> np.ndarray:
    index = amplitude * np.cos(2 * z) + absorption
    return 1j * laplacian @ field / (2 * k) + 1j * k0 * index * field

  result = solve_ivp(
    rhs, (0, LENGTH), _initial_field(nx, ny).ravel(), method='DOP853',
    rtol=REFERENCE_RTOL, atol=REFERENCE_RTOL / 10,
  )
  return result.y[:, -1]


@functools.cache
def _full_index_reference(nx: int, ny: int) -> np.ndarray:
  """Integrates dpsi/dz = i (sqrt(H(z)) - k) psi with DOP853.

  H = L + k0^2 (n0 + delta_n)^2 is real symmetric, and its square root
  is formed by an eigendecomposition. Every eigenvalue is positive on
  this grid, so the branch question does not arise.
  """
  laplacian = _laplacian_matrix(nx, ny)
  amplitude = _medium(nx, ny).ravel()
  k0 = 2 * np.pi / WAVELENGTH
  k = k0 * N0

  def root(z: float) -> np.ndarray:
    index = N0 + amplitude * np.cos(2 * z)
    values, vectors = np.linalg.eigh(laplacian + np.diag(k0**2 * index**2))
    assert values.min() > 0
    return (vectors * np.sqrt(values)) @ vectors.T

  def rhs(z: float, field: np.ndarray) -> np.ndarray:
    return 1j * (root(z) @ field - k * field)

  result = solve_ivp(
    rhs, (0, LENGTH), _initial_field(nx, ny).ravel(), method='DOP853',
    rtol=REFERENCE_RTOL, atol=REFERENCE_RTOL / 10,
  )
  return result.y[:, -1]


def _config(stepper: str, **overrides: Any) -> pws.SolverConfig:
  options = dict(
    method='spectral', stepper=stepper, linear_rtol=1e-13,
    linear_restart=32, krylov_rtol=1e-13,
  )
  if stepper in FULL_INDEX:
    options['propagator'] = 'helmholtz'
  if stepper == 'pade':
    options['pade_order'] = 6
  options.update(overrides)
  return pws.SolverConfig(**options)


def _solver(
  stepper: str,
  sim: pws.SimulationConfig,
  delta_n_fn: Callable[..., jax.Array] | None,
  pml: pws.PMLConfig = NO_PML,
  **overrides: Any,
) -> pws.ParaxialWaveSolver:
  with warnings.catch_warnings():
    warnings.simplefilter('ignore', RuntimeWarning)
    return pws.ParaxialWaveSolver(
      sim, _config(stepper, **overrides), pml, delta_n_fn,
    )


def _range_dependent(z: jax.Array, amplitude: jax.Array) -> jax.Array:
  return amplitude * jnp.cos(2.0 * z)


def _final(
  solver: pws.ParaxialWaveSolver,
  psi: jax.Array,
  medium: jax.Array | None,
  **kwargs: Any,
) -> jax.Array:
  return solver.solve(psi, medium=medium, return_history=False, **kwargs)[0]


def _relative_error(
  actual: np.ndarray | jax.Array,
  expected: np.ndarray,
) -> np.floating:
  actual = np.asarray(actual).ravel()
  return np.linalg.norm(actual - expected) / np.linalg.norm(expected)


def _observed_rates(errors: npt.ArrayLike) -> np.ndarray:
  errors = np.asarray(errors)
  return np.log2(errors[:-1] / errors[1:])


# --------------------------------------------------------------------------
# Convergence against independent references.
# --------------------------------------------------------------------------

@pytest.mark.parametrize('shape', [(6, 4), (7, 5)], ids=['even', 'odd'])
@pytest.mark.parametrize('absorption', [0.0, 0.01j], ids=['real', 'complex'])
@pytest.mark.parametrize('stepper,order', PARAXIAL)
def test_paraxial_steppers_converge_at_their_order(
  stepper: str,
  order: int,
  absorption: complex,
  shape: tuple[int, ...],
  x64: None,
) -> None:
  """Every paraxial stepper converges to one reference at its order.

  The odd grid has no unpaired Nyquist mode, so the even and odd cases
  exercise different branches of the wavenumber bookkeeping.
  """
  nx, ny = shape
  exact = _paraxial_reference(nx, ny, absorption)
  psi = jnp.asarray(_initial_field(nx, ny))
  amplitude = jnp.asarray(_medium(nx, ny))

  def delta_n_fn(z: jax.Array, medium: jax.Array) -> jax.Array:
    return medium * jnp.cos(2.0 * z) + absorption

  errors = []
  for nz in (6, 12, 24):
    solver = _solver(stepper, _grid(nx, ny, nz), delta_n_fn)
    errors.append(_relative_error(_final(solver, psi, amplitude), exact))

  # The reference must be far more accurate than the finest run.
  assert errors[-1] > 100 * REFERENCE_RTOL
  assert _observed_rates(errors) == pytest.approx([order, order], abs=0.25)


@pytest.mark.parametrize('stepper', FULL_INDEX)
def test_full_index_steppers_converge_at_second_order(
  stepper: str,
  x64: None,
) -> None:
  """Both full-index steppers freeze the medium at the step midpoint.

  That makes them second order in z for a range-dependent medium, even
  where the rational or Krylov approximation of the root is far more
  accurate than that.
  """
  exact = _full_index_reference(6, 4)
  psi = jnp.asarray(_initial_field())
  amplitude = jnp.asarray(_medium())

  errors = []
  for nz in (6, 12, 24):
    solver = _solver(stepper, _grid(nz=nz), _range_dependent)
    errors.append(_relative_error(_final(solver, psi, amplitude), exact))

  assert errors[-1] > 100 * REFERENCE_RTOL
  assert _observed_rates(errors) == pytest.approx([2, 2], abs=0.25)


# --------------------------------------------------------------------------
# Structural invariants, which hold to round-off rather than to the order.
# --------------------------------------------------------------------------

@pytest.mark.parametrize('stepper', ALL_STEPPERS)
def test_propagation_is_linear_in_the_initial_field(
  stepper: str,
  x64: None,
) -> None:
  """Superposition holds, so no stepper carries hidden field state."""
  solver = _solver(stepper, _grid(), _range_dependent)
  amplitude = jnp.asarray(_medium())
  first, second = _random_field(0), _random_field(1)
  a, b = 0.7 - 0.2j, -1.3 + 0.5j

  combined = _final(solver, a * first + b * second, amplitude)
  separate = (a * _final(solver, first, amplitude)
              + b * _final(solver, second, amplitude))

  assert combined == pytest.approx(separate, rel=1e-11, abs=1e-11)


@pytest.mark.parametrize('stepper', ALL_STEPPERS)
def test_propagation_commutes_with_translation(
  stepper: str,
  x64: None,
) -> None:
  """Shifting the field and the medium together shifts the output.

  Rolling both by different amounts along x and y catches any
  misalignment between how the medium and the field are indexed.
  """
  solver = _solver(stepper, _grid(), _range_dependent)
  amplitude = jnp.asarray(_medium())
  psi = _random_field(2)
  shift = (2, 1)

  def roll(array: jax.Array) -> jax.Array:
    return jnp.roll(array, shift, axis=(0, 1))

  shifted = _final(solver, roll(psi), roll(amplitude))

  assert shifted == pytest.approx(
    roll(_final(solver, psi, amplitude)), rel=1e-11, abs=1e-11,
  )


@pytest.mark.parametrize('stepper', ALL_STEPPERS)
def test_propagation_commutes_with_reflection(stepper: str, x64: None) -> None:
  """Mirroring x -> -x on the periodic grid commutes with propagation.

  This fails for a stencil that is not centred, or for a wavenumber
  grid whose positive and negative halves are mismatched.
  """
  solver = _solver(stepper, _grid(), _range_dependent)
  amplitude = jnp.asarray(_medium())
  psi = _random_field(3)

  def mirror(array: jax.Array) -> jax.Array:
    return jnp.roll(array[::-1, :], 1, axis=0)

  mirrored = _final(solver, mirror(psi), mirror(amplitude))

  assert mirrored == pytest.approx(
    mirror(_final(solver, psi, amplitude)), rel=1e-11, abs=1e-11,
  )


@pytest.mark.parametrize('stepper', ALL_STEPPERS)
def test_chained_solves_match_one_run(stepper: str, x64: None) -> None:
  """Two half-range solves joined through z_0 equal one full solve.

  The medium depends on z, so a kernel that placed its internal stage
  positions relative to zero rather than to z_0 would fail here.
  """
  sim = _grid(nz=8)
  full = _solver(stepper, sim, _range_dependent)
  # Same step size, half as many steps.
  half = _solver(stepper, dataclasses.replace(sim, nz=4), _range_dependent)
  amplitude = jnp.asarray(_medium())
  psi = _random_field(4)

  midway = _final(half, psi, amplitude)
  chained = _final(half, midway, amplitude, z_0=LENGTH / 2)

  assert chained == pytest.approx(
    _final(full, psi, amplitude), rel=1e-12, abs=1e-12,
  )


@pytest.mark.parametrize('stepper', ALL_STEPPERS)
def test_save_every_subsamples_the_history(stepper: str, x64: None) -> None:
  """A sparser history is a subsample of the dense one, step for step."""
  solver = _solver(stepper, _grid(), _range_dependent)
  amplitude = jnp.asarray(_medium())
  psi = _random_field(5)

  dense_final, dense = solver.solve(psi, medium=amplitude, save_every=1)
  sparse_final, sparse = solver.solve(psi, medium=amplitude, save_every=2)

  assert sparse.shape == (4, 6, 4)
  assert sparse == pytest.approx(dense[::2], rel=0, abs=1e-14)
  assert sparse_final == pytest.approx(dense_final, rel=0, abs=1e-14)


@pytest.mark.parametrize('stepper', SYMMETRIC)
def test_symmetric_steppers_are_reversible(stepper: str, x64: None) -> None:
  """Propagating the conjugated output recovers the conjugated input.

  For a real, z-independent index the generator is real symmetric, so
  conj(Phi_h(conj(psi))) = Phi_-h(psi), the inverse of a symmetric
  step. Non-symmetric steppers recover the input only to their
  truncation error, around 1e-9 to 1e-6 here, which is why they are
  not included.
  """
  solver = _solver(stepper, _grid(), lambda z, medium: medium)
  amplitude = jnp.asarray(_medium())
  psi = _random_field(6)

  forward = _final(solver, psi, amplitude)
  recovered = _final(solver, jnp.conj(forward), amplitude)

  assert recovered == pytest.approx(jnp.conj(psi), rel=1e-11, abs=1e-11)


@pytest.mark.parametrize('stepper', SYMMETRIC)
def test_symmetric_steppers_conserve_norm(stepper: str, x64: None) -> None:
  """A real index without absorber gives a unitary step."""
  solver = _solver(stepper, _grid(), _range_dependent)
  amplitude = jnp.asarray(_medium())
  psi = _random_field(7)

  out = _final(solver, psi, amplitude)

  assert jnp.linalg.norm(out) == pytest.approx(
    jnp.linalg.norm(psi), rel=1e-12,
  )


@pytest.mark.parametrize('stepper', ['split_step', 'magnus4'])
def test_uniform_index_is_an_exact_global_factor(
  stepper: str,
  x64: None,
) -> None:
  """A constant complex index multiplies the vacuum solution exactly.

  A constant potential commutes with diffraction, and both steppers
  integrate it without approximation, so the factor
  exp(i k0 c L) is reproduced to round-off. It fixes the refraction
  coefficient k0, including its imaginary part, independently of n0.
  """
  sim = _grid()
  constant = 0.04 + 0.01j
  uniform = _solver(stepper, sim, lambda z, medium: medium)
  vacuum = _solver(stepper, sim, None)
  psi = _random_field(8)

  out = _final(uniform, psi, jnp.asarray(constant))
  expected = (jnp.exp(1j * sim.k0 * constant * sim.lz)
              * _final(vacuum, psi, None))

  assert out == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize('stepper', [name for name, _ in PARAXIAL])
def test_absorbing_boundary_never_adds_power(stepper: str, x64: None) -> None:
  """With a real index, power is non-increasing at every saved plane."""
  sim = dataclasses.replace(_grid(16, 12, 10), dz=0.1)
  x, y, lx, ly = _coordinates(16, 12)
  amplitude = jnp.asarray(0.05 * np.cos(2 * np.pi * x / lx)
                          + 0.03 * np.sin(2 * np.pi * y / ly))
  solver = _solver(stepper, sim, _range_dependent,
                   pml=pws.PMLConfig(3, 3, 1.0))
  psi = _random_field(9, 16, 12)

  _, history = solver.solve(psi, medium=amplitude)
  norms = np.linalg.norm(np.asarray(history).reshape(len(history), -1),
                         axis=1)

  assert np.all(np.diff(norms) <= 1e-12 * norms[0])
  assert norms[-1] < norms[0]


# --------------------------------------------------------------------------
# Derivatives and precision.
# --------------------------------------------------------------------------

@pytest.mark.parametrize('stepper', ALL_STEPPERS)
def test_initial_field_gradient_matches_finite_differences(
  stepper: str,
  x64: None,
) -> None:
  """Reverse mode agrees with a central difference along a direction.

  JAX returns the conjugate cotangent for a real objective of a complex
  input, so the directional derivative pairs as Re(sum(g * v)).
  """
  solver = _solver(stepper, _grid(), _range_dependent)
  amplitude = jnp.asarray(_medium())
  psi = _random_field(10)
  direction = _random_field(11)
  weights = jnp.asarray(np.random.default_rng(12).normal(size=(6, 4)))

  def objective(field: jax.Array) -> jax.Array:
    out = _final(solver, field, amplitude)
    return jnp.sum(weights * jnp.abs(out)**2)

  gradient = jax.grad(objective)(psi)
  analytic = jnp.real(jnp.sum(gradient * direction))
  eps = 1e-6
  central = (objective(psi + eps * direction)
             - objective(psi - eps * direction)) / (2 * eps)

  assert analytic == pytest.approx(central, rel=1e-6)


@pytest.mark.parametrize('stepper', [s for s in ALL_STEPPERS if s != 'pade'])
def test_float32_tracks_float64(stepper: str) -> None:
  """Single precision stays within single-precision accuracy.

  The default solver tolerances are used: linear_rtol and krylov_rtol
  must sit above float32 resolution for the implicit steppers to accept
  their own solves. Padé is excluded because it requires float64.
  """
  amplitude = _medium()
  psi = _initial_field()
  overrides = dict(linear_rtol=1e-6, krylov_rtol=1e-6)

  def run(
    enable_x64: bool,
    real: DTypeLike,
    complex_: DTypeLike,
  ) -> np.ndarray:
    previous = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', enable_x64)
    try:
      solver = _solver(stepper, _grid(), _range_dependent, **overrides)
      out = _final(solver, jnp.asarray(psi, complex_),
                   jnp.asarray(amplitude, real))
      return np.asarray(out)
    finally:
      jax.config.update('jax_enable_x64', previous)

  single = run(False, jnp.float32, jnp.complex64)
  double = run(True, jnp.float64, jnp.complex128)

  assert single.dtype == np.complex64
  assert _relative_error(single, double.ravel()) < 1e-5
