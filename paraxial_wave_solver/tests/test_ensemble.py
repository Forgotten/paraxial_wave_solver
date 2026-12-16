"""Tests for the chunked ensemble driver.

The pair that carries the most weight is `test_ensemble_matches_serial_loop`
and `test_chunk_size_does_not_change_results`: between them they pin that the
driver is a pure reorganization of work, so that chunking cannot be mistaken
for a physical parameter.
"""

import jax
import jax.numpy as jnp
import pytest

from paraxial_wave_solver.src.config import (
  PMLConfig,
  SimulationConfig,
  SolverConfig,
)
from paraxial_wave_solver.src.diagnostics import ensemble_statistics
from paraxial_wave_solver.src.ensemble import (
  ensemble_solve,
  ensemble_standard_error,
)
from paraxial_wave_solver.src.solvers import ParaxialWaveSolver
from paraxial_wave_solver.src.utils import gaussian_beam, phase_screen

CORRELATION_LENGTH = 2e-3
STRENGTH = 2e-6


def _turbulence_solver(
  nx: int = 32,
  nz: int = 8,
) -> tuple[ParaxialWaveSolver, SimulationConfig, jax.Array]:
  """Returns a small solver whose medium argument is a PRNG key."""
  sim_config = SimulationConfig(
    nx=nx, ny=nx, dx=4e-4, dy=4e-4, dz=2.5e-2, nz=nz,
    wavelength=632.8e-9, n0=1.33,
  )
  solver_config = SolverConfig(method='spectral', stepper='split_step')
  pml_config = PMLConfig(width_x=4, width_y=4, strength=2.0)

  def delta_n_fn(z: jax.Array, key: jax.Array) -> jax.Array:
    step = jnp.floor(z / sim_config.dz).astype(int)
    return phase_screen(
      jax.random.fold_in(key, step), sim_config, CORRELATION_LENGTH, STRENGTH
    )

  solver = ParaxialWaveSolver(
    sim_config, solver_config, pml_config, delta_n_fn
  )
  return solver, sim_config, gaussian_beam(sim_config, w0=2e-3)


# --------------------------------------------------------------------------
# The driver is a pure reorganization of work.
# --------------------------------------------------------------------------

def test_ensemble_matches_serial_loop(x64: None) -> None:
  """The driver reproduces a Python loop over the same keys, realization by
  realization."""
  solver, _, psi_0 = _turbulence_solver()
  keys = jax.random.split(jax.random.PRNGKey(0), 6)

  batched, _ = ensemble_solve(solver, psi_0, keys, chunk_size=3)
  serial = jnp.stack(
    [solver.solve(psi_0, medium=k, return_history=False)[0] for k in keys]
  )

  assert batched.shape == serial.shape
  assert batched == pytest.approx(serial, rel=1e-5, abs=1e-12)


@pytest.mark.parametrize('chunk_size', [1, 2, 3, 4, 8, 16])
def test_chunk_size_does_not_change_results(
  chunk_size: int,
  x64: None,
) -> None:
  """chunk_size is a memory control, so every value gives the same fields."""
  solver, _, psi_0 = _turbulence_solver()
  keys = jax.random.split(jax.random.PRNGKey(1), 8)

  reference, _ = ensemble_solve(solver, psi_0, keys)
  chunked, _ = ensemble_solve(solver, psi_0, keys, chunk_size=chunk_size)

  assert chunked.shape == (8, 32, 32)
  assert reference == pytest.approx(chunked, rel=1e-5, abs=1e-12)


@pytest.mark.parametrize(
  'n_realizations,chunk_size', [(10, 4), (7, 3), (5, 8), (1, 1), (9, 2)]
)
def test_ragged_ensemble_is_trimmed(
  n_realizations: int,
  chunk_size: int,
  x64: None,
) -> None:
  """A ragged final chunk is padded internally, never returned."""
  solver, _, psi_0 = _turbulence_solver()
  keys = jax.random.split(jax.random.PRNGKey(2), n_realizations)

  fields, _ = ensemble_solve(solver, psi_0, keys, chunk_size=chunk_size)
  serial = jnp.stack(
    [solver.solve(psi_0, medium=k, return_history=False)[0] for k in keys]
  )

  assert fields.shape[0] == n_realizations
  assert fields == pytest.approx(serial, rel=1e-5, abs=1e-12)


def test_distinct_keys_give_distinct_fields() -> None:
  """Each realization sees its own medium, not a shared one."""
  solver, _, psi_0 = _turbulence_solver()
  keys = jax.random.split(jax.random.PRNGKey(3), 4)

  fields, _ = ensemble_solve(solver, psi_0, keys, chunk_size=2)

  for i in range(4):
    for j in range(i + 1, 4):
      assert fields[i] != pytest.approx(fields[j], rel=1e-5, abs=1e-8)


def test_typed_prng_keys_are_accepted() -> None:
  """Both raw uint32 and typed PRNG keys index realizations."""
  solver, _, psi_0 = _turbulence_solver()
  typed = jax.random.split(jax.random.key(4), 4)

  fields, _ = ensemble_solve(solver, psi_0, typed, chunk_size=2)

  assert fields.shape == (4, 32, 32)
  assert bool(jnp.all(jnp.isfinite(fields)))


# --------------------------------------------------------------------------
# Memory.
# --------------------------------------------------------------------------

def test_ensemble_peak_memory_is_flat_in_n() -> None:
  """At fixed chunk_size, compiled scratch does not grow with the ensemble.

  This is the property that distinguishes `lax.map` over chunks from a plain
  `vmap` over the whole ensemble. Measured through the compiled module's own
  accounting rather than process RSS, which is a high-water mark and reports
  a growing loop as flat.
  """
  solver, _, psi_0 = _turbulence_solver(nx=64, nz=8)

  def temp_bytes(n_realizations: int) -> int:
    keys = jax.random.split(jax.random.PRNGKey(5), n_realizations)
    fn = jax.jit(
      lambda k: ensemble_solve(solver, psi_0, k, chunk_size=2)[0]
    )
    compiled = fn.lower(keys).compile()
    return compiled.memory_analysis().temp_size_in_bytes

  small = temp_bytes(4)
  large = temp_bytes(32)

  # An 8x ensemble at the same chunk size. A plain vmap would grow with it.
  assert large < 2.0 * small, f"{small} -> {large} bytes over an 8x ensemble"


# --------------------------------------------------------------------------
# Composition with the rest of the package.
# --------------------------------------------------------------------------

def test_ensemble_is_jittable_and_differentiable(x64: None) -> None:
  """grad flows through the driver, with a value fixed by linearity.

  The solver is linear in psi_0 and the objective is quadratic in it, so
  scaling the input by `a` scales the objective by a^2 exactly. The gradient
  at a is therefore 2 * a * objective(1), independently of the medium.
  """
  solver, _, psi_0 = _turbulence_solver()
  keys = jax.random.split(jax.random.PRNGKey(6), 4)

  @jax.jit
  def objective(amplitude: jax.Array) -> jax.Array:
    fields, _ = ensemble_solve(
      solver, amplitude * psi_0, keys, chunk_size=2
    )
    return jnp.mean(jnp.abs(fields)**2)

  gradient = jax.grad(objective)(2.0)
  expected = 2 * 2.0 * objective(1.0)

  assert jnp.isfinite(gradient)
  assert gradient == pytest.approx(expected, rel=1e-8, abs=1e-8)


def test_ensemble_with_observable_fn(x64: None) -> None:
  """An observable collapses each realization to numbers, not fields."""
  solver, sim_config, psi_0 = _turbulence_solver(nz=8)
  keys = jax.random.split(jax.random.PRNGKey(7), 6)

  fields, history = ensemble_solve(
    solver, psi_0, keys,
    chunk_size=3,
    return_history=True,
    save_every=2,
    observable_fn=lambda psi, z: jnp.sum(jnp.abs(psi)**2),
  )

  assert fields.shape == (6, 32, 32)
  # (n_realizations, nz // save_every), not a field volume.
  assert history.shape == (6, 4)

  serial = jnp.stack([
    solver.solve(
      psi_0, medium=k, save_every=2,
      observable_fn=lambda psi, z: jnp.sum(jnp.abs(psi)**2),
    )[1]
    for k in keys
  ])
  assert history == pytest.approx(serial, rel=1e-5, abs=1e-12)


def test_ensemble_history_of_fields_has_a_realization_axis(x64: None) -> None:
  """With return_history and no observable, histories stack per realization."""
  solver, _, psi_0 = _turbulence_solver(nz=8)
  keys = jax.random.split(jax.random.PRNGKey(8), 3)

  _, history = ensemble_solve(
    solver, psi_0, keys, chunk_size=3, return_history=True, save_every=4
  )

  assert history.shape == (3, 2, 32, 32)


# --------------------------------------------------------------------------
# Rejected inputs.
# --------------------------------------------------------------------------

def test_empty_ensemble_is_rejected() -> None:
  solver, _, psi_0 = _turbulence_solver()
  keys = jax.random.split(jax.random.PRNGKey(9), 1)[:0]

  with pytest.raises(ValueError, match='at least one realization'):
    ensemble_solve(solver, psi_0, keys)


@pytest.mark.parametrize('chunk_size', [0, -1])
def test_non_positive_chunk_size_is_rejected(chunk_size: int) -> None:
  solver, _, psi_0 = _turbulence_solver()
  keys = jax.random.split(jax.random.PRNGKey(10), 4)

  with pytest.raises(ValueError, match='chunk_size must be positive'):
    ensemble_solve(solver, psi_0, keys, chunk_size=chunk_size)


def test_donation_is_rejected() -> None:
  """psi_0 is shared across realizations, so donating it is a correctness bug
  rather than an optimization."""
  solver, _, psi_0 = _turbulence_solver()
  keys = jax.random.split(jax.random.PRNGKey(11), 4)

  with pytest.raises(ValueError, match='donate_psi_0 is incompatible'):
    ensemble_solve(solver, psi_0, keys, donate_psi_0=True)


# --------------------------------------------------------------------------
# Bootstrap standard error.
# --------------------------------------------------------------------------

def test_bootstrap_recovers_the_standard_error_of_a_mean(x64: None) -> None:
  """For the mean of normal samples the standard error is sigma / sqrt(n).

  The bootstrap has no knowledge of that formula, so reproducing it is a real
  check rather than a restatement of the implementation.
  """
  n_realizations = 400
  sigma = 3.0
  samples = sigma * jax.random.normal(
    jax.random.PRNGKey(0), (n_realizations,)
  )

  error = ensemble_standard_error(
    samples, jnp.mean, jax.random.PRNGKey(1), n_resamples=400
  )

  expected = float(jnp.std(samples)) / jnp.sqrt(n_realizations)
  assert float(error) == pytest.approx(expected, rel=0.15)


def test_bootstrap_error_shrinks_as_one_over_sqrt_n(x64: None) -> None:
  """Quadrupling the ensemble halves the standard error."""
  key = jax.random.PRNGKey(2)

  def error_at(n_realizations: int) -> float:
    samples = jax.random.normal(key, (n_realizations,))
    return float(ensemble_standard_error(
      samples, jnp.mean, jax.random.PRNGKey(3), n_resamples=600
    ))

  small = error_at(250)
  large = error_at(1000)

  assert large / small == pytest.approx(0.5, rel=0.15)


def test_bootstrap_handles_a_pytree_valued_statistic(x64: None) -> None:
  """A statistic returning a dict gets an error per entry, elementwise."""
  solver, sim_config, psi_0 = _turbulence_solver()
  keys = jax.random.split(jax.random.PRNGKey(4), 12)
  fields, _ = ensemble_solve(solver, psi_0, keys, chunk_size=4)

  errors = ensemble_standard_error(
    fields,
    lambda f: ensemble_statistics(f, sim_config),
    jax.random.PRNGKey(5),
    n_resamples=16,
  )

  assert set(errors) == set(ensemble_statistics(fields, sim_config))
  assert jnp.ndim(errors['wander_x']) == 0
  assert errors['mean_intensity'].shape == (32, 32)
  assert float(errors['wander_x']) > 0.0


def test_bootstrap_is_deterministic_in_its_key(x64: None) -> None:
  """The same key gives the same standard error; a different one does not."""
  samples = jax.random.normal(jax.random.PRNGKey(6), (200,))

  first = ensemble_standard_error(
    samples, jnp.mean, jax.random.PRNGKey(7), n_resamples=64
  )
  again = ensemble_standard_error(
    samples, jnp.mean, jax.random.PRNGKey(7), n_resamples=64
  )
  other = ensemble_standard_error(
    samples, jnp.mean, jax.random.PRNGKey(8), n_resamples=64
  )

  assert float(first) == float(again)
  assert float(first) != float(other)


@pytest.mark.parametrize('chunk_size', [1, 4, 16, None])
def test_bootstrap_chunk_size_does_not_change_the_result(
  chunk_size: int | None,
  x64: None,
) -> None:
  """Chunking resamples is a memory control, not a change of estimator."""
  samples = jax.random.normal(jax.random.PRNGKey(9), (120,))

  reference = ensemble_standard_error(
    samples, jnp.mean, jax.random.PRNGKey(10), n_resamples=48, chunk_size=1
  )
  chunked = ensemble_standard_error(
    samples, jnp.mean, jax.random.PRNGKey(10), n_resamples=48,
    chunk_size=chunk_size,
  )

  assert float(chunked) == pytest.approx(float(reference), rel=1e-12)


def test_bootstrap_of_a_degenerate_ensemble_is_zero(x64: None) -> None:
  """Identical realizations cannot be resampled into disagreement."""
  samples = jnp.full((32,), 2.5)

  error = ensemble_standard_error(
    samples, jnp.mean, jax.random.PRNGKey(11), n_resamples=32
  )

  assert float(error) == pytest.approx(0.0, abs=1e-14)
