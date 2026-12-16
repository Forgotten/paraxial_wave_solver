from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from paraxial_wave_solver.src.config import (
  PMLConfig,
  SimulationConfig,
  SolverConfig,
)
from paraxial_wave_solver.src.solvers import ParaxialWaveSolver
from paraxial_wave_solver.src.utils import (
  phase_screen,
  random_medium,
  random_medium_spectral,
)


def _config(nx: int = 32, ny: int = 32, nz: int = 32) -> SimulationConfig:
  return SimulationConfig(
    nx=nx, ny=ny, dx=0.1, dy=0.1, dz=0.1, nz=nz, wavelength=1.0
  )


def test_random_medium_shape_and_strength() -> None:
  sim_config = _config()
  delta_n = random_medium(
    sim_config, correlation_length=0.5, strength=1e-3,
    key=jax.random.PRNGKey(0),
  )
  assert delta_n.shape == (sim_config.nx, sim_config.ny, sim_config.nz)
  assert jnp.isrealobj(delta_n)
  assert jnp.std(delta_n) == pytest.approx(1e-3, rel=1e-5, abs=1e-8)


def test_random_medium_is_reproducible() -> None:
  sim_config = _config()
  kwargs = dict(correlation_length=0.5, strength=1e-3)
  first = random_medium(sim_config, key=jax.random.PRNGKey(7), **kwargs)
  second = random_medium(sim_config, key=jax.random.PRNGKey(7), **kwargs)
  other = random_medium(sim_config, key=jax.random.PRNGKey(8), **kwargs)
  assert first == pytest.approx(second, rel=1e-5, abs=1e-8)
  assert first != pytest.approx(other, rel=1e-5, abs=1e-8)


@pytest.mark.parametrize("correlation_length", [0.3, 0.4, 0.6])
def test_random_medium_correlation_length(
  correlation_length: float,
  x64: None,
) -> None:
  """The medium's correlation really is the requested length.

  Measured at a lag of one correlation length, where the autocorrelation of a
  Gaussian-correlated field is exp(-1) and the measurement is most sensitive.
  A lag-one check is a far weaker instrument: at dx << L the correlation is
  ~1 whatever the length is, so halving L moves it by less than the tolerance
  and the error goes unnoticed.
  """
  sim_config = _config(nx=64, ny=64, nz=64)
  delta_n = random_medium(
    sim_config, correlation_length=correlation_length, strength=1.0,
    key=jax.random.PRNGKey(3),
  )
  lag = int(round(correlation_length / sim_config.dx))
  shifted = jnp.roll(delta_n, lag, axis=0)
  measured = float(jnp.mean(delta_n * shifted) / jnp.mean(delta_n**2))
  assert measured == pytest.approx(float(jnp.exp(-1.0)), abs=0.06), (
    f"correlation at lag = L is {measured:.4f}, expected {jnp.exp(-1.0):.4f}"
  )


def test_random_medium_spectral_shape_and_realness() -> None:
  sim_config = _config()
  volume = random_medium_spectral(
    sim_config, Cn2=1e-13, L0=2e-2, l0=1e-3, key=jax.random.PRNGKey(1)
  )
  assert volume.shape == (sim_config.nx, sim_config.ny, sim_config.nz)
  assert jnp.isrealobj(volume)
  assert bool(jnp.all(jnp.isfinite(volume)))


def test_random_medium_spectral_scales_with_cn2() -> None:
  """Fluctuation amplitude scales as sqrt(Cn2)."""
  sim_config = _config()
  kwargs = dict(L0=2e-2, l0=1e-3, key=jax.random.PRNGKey(1))
  weak = random_medium_spectral(sim_config, Cn2=1e-13, **kwargs)
  strong = random_medium_spectral(sim_config, Cn2=1e-11, **kwargs)
  ratio = float(jnp.std(strong) / jnp.std(weak))
  assert ratio == pytest.approx(10.0, rel=1e-3)


# --------------------------------------------------------------------------
# Streaming phase screens.
# --------------------------------------------------------------------------

def test_phase_screen_shape_and_strength(x64: None) -> None:
  sim_config = _config(nx=64, ny=64)
  screen = phase_screen(
    jax.random.PRNGKey(0), sim_config, correlation_length=0.5, strength=1e-3
  )
  assert screen.shape == (sim_config.nx, sim_config.ny)
  assert jnp.isrealobj(screen)
  assert jnp.std(screen) == pytest.approx(1e-3, rel=1e-5, abs=1e-8)


def test_phase_screen_is_reproducible_and_key_dependent(x64: None) -> None:
  sim_config = _config(nx=64, ny=64)
  kwargs = dict(sim_config=sim_config, correlation_length=0.5, strength=1e-3)
  a = phase_screen(jax.random.PRNGKey(3), **kwargs)
  b = phase_screen(jax.random.PRNGKey(3), **kwargs)
  c = phase_screen(jax.random.PRNGKey(4), **kwargs)
  assert a == pytest.approx(b, rel=1e-5, abs=1e-8)
  assert a != pytest.approx(c, rel=1e-5, abs=1e-8)
  # fold_in is the intended way to get a screen per propagation step.
  base = jax.random.PRNGKey(5)
  assert phase_screen(jax.random.fold_in(base, 0), **kwargs) != pytest.approx(
    phase_screen(jax.random.fold_in(base, 1), **kwargs), rel=1e-5, abs=1e-8,
  )


def test_phase_screen_matches_volume_transverse_statistics(x64: None) -> None:
  """Screens reproduce a slice of random_medium across the transverse plane.

  This is what makes the streaming form a substitute rather than a different
  medium: same variance, same transverse correlation.
  """
  sim_config = _config(nx=128, ny=128, nz=64)
  correlation_length, strength = 0.8, 1e-3

  volume = random_medium(
    sim_config, correlation_length=correlation_length, strength=strength,
    key=jax.random.PRNGKey(0),
  )
  base = jax.random.PRNGKey(1)
  screens = jnp.stack(
    [
      phase_screen(
        jax.random.fold_in(base, i), sim_config, correlation_length, strength
      )
      for i in range(sim_config.nz)
    ],
    axis=-1,
  )

  def lag_one(field: jax.Array, axis: int) -> float:
    return float(
      jnp.mean(field * jnp.roll(field, 1, axis=axis)) / jnp.mean(field**2)
    )

  assert jnp.std(screens) == pytest.approx(
    jnp.std(volume), rel=0.05, abs=1e-8,
  )
  assert lag_one(screens, 0) == pytest.approx(lag_one(volume, 0), abs=0.02)
  assert lag_one(screens, 1) == pytest.approx(lag_one(volume, 1), abs=0.02)


def test_phase_screens_are_uncorrelated_along_z(x64: None) -> None:
  """The documented difference: independent screens carry no z-correlation.

  random_medium filters isotropically in three dimensions, so its slices are
  correlated along z. Screens drawn from independent keys are the thin-screen
  limit instead. Asserting it keeps the approximation explicit rather than
  letting it be discovered later.
  """
  sim_config = _config(nx=64, ny=64, nz=64)
  correlation_length, strength = 0.8, 1e-3

  volume = random_medium(
    sim_config, correlation_length=correlation_length, strength=strength,
    key=jax.random.PRNGKey(0),
  )
  base = jax.random.PRNGKey(1)
  screens = jnp.stack(
    [
      phase_screen(
        jax.random.fold_in(base, i), sim_config, correlation_length, strength
      )
      for i in range(sim_config.nz)
    ],
    axis=-1,
  )

  def longitudinal_lag_one(field: jax.Array) -> float:
    return float(
      jnp.mean(field * jnp.roll(field, 1, axis=2)) / jnp.mean(field**2)
    )

  assert longitudinal_lag_one(volume) > 0.5
  assert longitudinal_lag_one(screens) == pytest.approx(0, abs=0.05)


def test_streaming_screens_propagate_and_differentiate(x64: None) -> None:
  """A medium given as a key, not a volume, still solves and differentiates."""
  sim_config = _config(nx=64, ny=64, nz=20)
  solver_config = SolverConfig(method='spectral', stepper='split_step')

  def delta_n_fn(
    z: jax.Array,
    medium: tuple[jax.Array, jax.Array],
  ) -> jax.Array:
    key, strength = medium
    step = jnp.floor(z / sim_config.dz).astype(int)
    return phase_screen(
      jax.random.fold_in(key, step), sim_config,
      correlation_length=0.5, strength=strength,
    )

  solver = ParaxialWaveSolver(
    sim_config, solver_config, PMLConfig(0, 0, 0.0), delta_n_fn
  )
  x = jnp.arange(sim_config.nx) * sim_config.dx
  r2 = ((x[:, None] - sim_config.lx / 2)**2
        + (x[None, :] - sim_config.ly / 2)**2)
  psi_0 = jnp.exp(-r2 / 4.0).astype(complex)

  def objective(strength: float | jax.Array) -> jax.Array:
    psi, _ = solver.solve(
      psi_0, medium=(jax.random.PRNGKey(0), strength), return_history=False
    )
    return jnp.sum(jnp.abs(psi)**2 * r2)

  value = objective(1e-3)
  gradient = jax.grad(objective)(1e-3)
  assert jnp.isfinite(value)
  assert jnp.isfinite(gradient)


def _mean_power_spectrum(
  sample: Callable[[jax.Array], jax.Array],
  shape: tuple[int, ...],
  n_samples: int = 4000,
) -> np.ndarray:
  """Returns the ensemble-averaged power of every Fourier mode."""
  keys = jax.random.split(jax.random.PRNGKey(21), n_samples)

  def power(key: jax.Array) -> jax.Array:
    return jnp.abs(jnp.fft.fftn(sample(key)))**2

  mean = jnp.mean(jax.lax.map(power, keys, batch_size=200), axis=0)
  assert mean.shape == shape
  return np.asarray(mean)


@pytest.mark.parametrize('kind', ['screen', 'volume'])
@pytest.mark.parametrize('n', [8, 7], ids=['even', 'odd'])
def test_gaussian_media_have_an_isotropic_spectrum(
  kind: str,
  n: int,
  x64: None,
) -> None:
  """Every mode carries the power of the target spectrum, on every axis.

  Independent complex draws on a reduced half-spectrum lose half the power
  on its boundary planes, which no rescaling of the total variance repairs.
  Unequal spacings check the physical wavenumber of each axis as well.
  """
  length = 1.0
  sim_config = SimulationConfig(
    nx=n, ny=n + 1, dx=1.0, dy=0.8, dz=0.9, nz=n, wavelength=1.0
  )
  spacings = (1.0, 0.8, 0.9)
  if kind == 'screen':
    shape: tuple[int, ...] = (n, n + 1)

    def sample(key: jax.Array) -> jax.Array:
      return phase_screen(key, sim_config, length, 1.0)
  else:
    shape = (n, n + 1, n)

    def sample(key: jax.Array) -> jax.Array:
      return random_medium(sim_config, length, 1.0, key)

  grids = np.meshgrid(
    *[2 * np.pi * np.fft.fftfreq(m, d)
      for m, d in zip(shape, spacings, strict=False)],
    indexing='ij',
  )
  k_squared = sum(grid**2 for grid in grids)
  target = np.exp(-k_squared * length**2 / 4)
  ratio = _mean_power_spectrum(sample, shape) / target
  # The zero mode is excluded: rescaling by the sample standard deviation,
  # which subtracts the mean, acts on it differently.
  ratio = np.delete(ratio.ravel(), 0)

  assert ratio / ratio.mean() == pytest.approx(1.0, abs=0.15)


# ---------------------------------------------------------------------------
# Spectra that leave no varying mode.
# ---------------------------------------------------------------------------


def _draw(
  kind: str,
  sim_config: SimulationConfig,
  correlation_length: float,
  strength: float | jax.Array,
) -> jax.Array:
  key = jax.random.PRNGKey(0)
  if kind == 'volume':
    return random_medium(sim_config, correlation_length, strength, key)
  return phase_screen(key, sim_config, correlation_length, strength)


def _small_config(n: int) -> SimulationConfig:
  return SimulationConfig(nx=n, ny=n, dx=1., dy=1., dz=1., nz=n,
                          wavelength=1.)


@pytest.mark.parametrize('kind', ['volume', 'screen'])
@pytest.mark.parametrize('n, length', [(1, 1.), (4, 1.), (4, 1e3)])
def test_zero_strength_is_a_zero_perturbation(
  kind: str,
  n: int,
  length: float,
) -> None:
  traced = jax.jit(lambda s: _draw(kind, _small_config(n), length, s))
  for out in (_draw(kind, _small_config(n), length, 0.), traced(0.)):
    assert jnp.all(out == 0)


@pytest.mark.parametrize('kind', ['volume', 'screen'])
@pytest.mark.parametrize('n, length', [(1, 1.), (4, 1e3), (4, np.inf)])
def test_unrealizable_fluctuations_are_rejected(
  kind: str,
  n: int,
  length: float,
) -> None:
  with pytest.raises(ValueError, match='varying mode'):
    _draw(kind, _small_config(n), length, 1e-6)
  traced = jax.jit(lambda s: _draw(kind, _small_config(n), length, s))
  assert jnp.all(jnp.isnan(traced(1e-6)))


@pytest.mark.parametrize('kind', ['volume', 'screen'])
def test_strength_is_realized_up_to_the_domain_length(kind: str) -> None:
  config = _small_config(4)
  for length in (.5, 2., 4.):
    out = _draw(kind, config, length, 1e-6)
    traced = jax.jit(lambda s, k=length: _draw(kind, config, k, s))(1e-6)
    assert float(jnp.std(out)) == pytest.approx(1e-6, rel=1e-3)
    assert traced == pytest.approx(out, rel=1e-5)


@pytest.mark.parametrize('kind', ['volume', 'screen'])
def test_gradient_with_respect_to_strength_is_the_unit_fluctuation(
  kind: str,
) -> None:
  config = _small_config(8)

  def objective(strength: float | jax.Array) -> jax.Array:
    return jnp.sum(_draw(kind, config, 2., strength)**2)

  expected = 2*objective(1.)
  assert float(jax.grad(objective)(1.)) == pytest.approx(float(expected),
                                                         rel=1e-5)
