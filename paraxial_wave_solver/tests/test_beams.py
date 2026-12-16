
import jax
import jax.numpy as jnp
import pytest
from scipy.special import genlaguerre, hermite

from paraxial_wave_solver.src.config import (
  PMLConfig,
  SimulationConfig,
  SolverConfig,
)
from paraxial_wave_solver.src.solvers import ParaxialWaveSolver
from paraxial_wave_solver.src.utils import (
  _hermite_h,
  _laguerre_l,
  gaussian_beam,
  hermite_gaussian_beam,
  laguerre_gaussian_beam,
)

NO_PML = PMLConfig(width_x=0, width_y=0, strength=0.0)


def _power(psi: jax.Array, sim_config: SimulationConfig) -> jax.Array:
  return jnp.sum(jnp.abs(psi)**2) * sim_config.dx * sim_config.dy


# --------------------------------------------------------------------------
# Special function evaluation.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n", [0, 1, 2, 5, 10, 20])
def test_hermite_recurrence_matches_scipy(n: int, x64: None) -> None:
  """The recurrence agrees with scipy, which the coefficient form stops doing.

  hermite(20) has coefficients reaching 4e13; evaluating through them loses
  most of the float32 mantissa to cancellation.
  """
  x = jnp.linspace(-3.0, 3.0, 101)
  expected = jnp.polyval(jnp.asarray(hermite(n).coef), x)
  assert _hermite_h(n, x) == pytest.approx(expected, rel=1e-8, abs=1e-8)


@pytest.mark.parametrize("p,alpha", [(0, 0), (1, 0), (3, 2), (5, 1), (8, 4)])
def test_laguerre_recurrence_matches_scipy(
  p: int,
  alpha: int,
  x64: None,
) -> None:
  x = jnp.linspace(0.0, 8.0, 101)
  expected = jnp.polyval(jnp.asarray(genlaguerre(p, alpha).coef), x)
  assert _laguerre_l(p, alpha, x) == pytest.approx(
    expected, rel=1e-8, abs=1e-8,
  )


def test_hermite_high_order_is_stable_in_float32() -> None:
  """High-order HG modes stay accurate in float32 via the recurrence."""
  import numpy as np

  sim_config = SimulationConfig(
    nx=128, ny=128, dx=0.1, dy=0.1, dz=0.1, nz=10, wavelength=1.0
  )
  psi32 = np.asarray(hermite_gaussian_beam(sim_config, w0=3.0, n=20, m=0))

  jax.config.update("jax_enable_x64", True)
  try:
    psi64 = np.asarray(hermite_gaussian_beam(sim_config, w0=3.0, n=20, m=0))
  finally:
    jax.config.update("jax_enable_x64", False)

  rel = (np.linalg.norm(psi32.astype(np.complex128) - psi64)
         / np.linalg.norm(psi64))
  assert rel < 1e-5, f"float32 HG_20 differs from float64 by {rel}"


# --------------------------------------------------------------------------
# Normalization.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("w0", [1.0, 2.0, 3.0])
def test_lg_and_hg_carry_unit_power(w0: float, x64: None) -> None:
  """LG and HG modes are power-normalized independently of the waist.

  They used to carry w0**2 instead of 1, because the amplitude prefactor was
  written w0 / w(z) rather than 1 / w(z).
  """
  sim_config = SimulationConfig(
    nx=512, ny=512, dx=0.05, dy=0.05, dz=0.1, nz=10, wavelength=1.0
  )
  for psi in (laguerre_gaussian_beam(sim_config, w0=w0, p=0, l=0),
              hermite_gaussian_beam(sim_config, w0=w0, n=0, m=0)):
    assert _power(psi, sim_config) == pytest.approx(1.0, rel=1e-4, abs=1e-8)


@pytest.mark.parametrize("mode", [(1, 0), (0, 2), (2, 3)])
def test_hg_higher_modes_carry_unit_power(
  mode: tuple[int, int],
  x64: None,
) -> None:
  n, m = mode
  sim_config = SimulationConfig(
    nx=512, ny=512, dx=0.05, dy=0.05, dz=0.1, nz=10, wavelength=1.0
  )
  psi = hermite_gaussian_beam(sim_config, w0=2.0, n=n, m=m)
  assert _power(psi, sim_config) == pytest.approx(1.0, rel=1e-3, abs=1e-8)


@pytest.mark.parametrize("mode", [(0, 1), (1, 0), (1, 2), (2, -3)])
def test_lg_higher_modes_carry_unit_power(
  mode: tuple[int, int],
  x64: None,
) -> None:
  p, l = mode
  sim_config = SimulationConfig(
    nx=512, ny=512, dx=0.05, dy=0.05, dz=0.1, nz=10, wavelength=1.0
  )
  psi = laguerre_gaussian_beam(sim_config, w0=2.0, p=p, l=l)
  assert _power(psi, sim_config) == pytest.approx(1.0, rel=1e-3, abs=1e-8)


def test_gaussian_beam_is_peak_normalized() -> None:
  """gaussian_beam keeps its peak-1 convention; the docstring says so."""
  sim_config = SimulationConfig(
    nx=128, ny=128, dx=0.1, dy=0.1, dz=0.1, nz=10, wavelength=1.0
  )
  psi = gaussian_beam(sim_config, w0=2.0)
  assert jnp.abs(psi).max() == pytest.approx(1.0, rel=1e-5, abs=1e-8)


def test_gaussian_beam_power_scaling() -> None:
  """Requesting a total power rescales the beam to exactly that power."""
  sim_config = SimulationConfig(
    nx=128, ny=128, dx=0.1, dy=0.1, dz=0.1, nz=10, wavelength=1.0
  )
  psi = gaussian_beam(sim_config, w0=1.0, power=2.5)
  assert _power(psi, sim_config) == pytest.approx(2.5, rel=1e-5, abs=1e-8)


def test_laguerre_gaussian_power_normalization() -> None:
  sim_config = SimulationConfig(
    nx=128, ny=128, dx=0.05, dy=0.05, dz=0.1, nz=10,
    wavelength=0.6328e-6, n0=1.33,
  )
  psi = laguerre_gaussian_beam(
    sim_config, w0=0.5, p=1, l=2, z=1.0, power=0.05
  )
  assert _power(psi, sim_config) == pytest.approx(
    0.05, rel=1e-5, abs=1e-8,
  )


# --------------------------------------------------------------------------
# Mode relationships.
# --------------------------------------------------------------------------

def test_lg_p0_l0_matches_gaussian(x64: None) -> None:
  """LG_00 and the fundamental Gaussian agree once power-normalized."""
  sim_config = SimulationConfig(
    nx=128, ny=128, dx=0.1, dy=0.1, dz=0.1, nz=10, wavelength=1.0
  )
  kwargs = dict(w0=1.5, z=3.0, power=1.0, envelope_only=True)
  psi_lg = laguerre_gaussian_beam(sim_config, p=0, l=0, **kwargs)
  psi_gauss = gaussian_beam(sim_config, **kwargs)
  assert psi_lg == pytest.approx(psi_gauss, rel=1e-5, abs=1e-8)


def test_hermite_gaussian_n0_m0_matches_gaussian(x64: None) -> None:
  sim_config = SimulationConfig(
    nx=128, ny=128, dx=0.1, dy=0.1, dz=0.1, nz=10, wavelength=1.0
  )
  kwargs = dict(w0=1.5, z=2.5, power=1.0, envelope_only=True)
  psi_hg = hermite_gaussian_beam(sim_config, n=0, m=0, **kwargs)
  psi_gauss = gaussian_beam(sim_config, **kwargs)
  assert psi_hg == pytest.approx(psi_gauss, rel=1e-5, abs=1e-8)


def test_lg00_and_hg00_agree_without_power_normalization(x64: None) -> None:
  """The two families share one amplitude convention, not two."""
  sim_config = SimulationConfig(
    nx=256, ny=256, dx=0.08, dy=0.08, dz=0.1, nz=10, wavelength=1.0
  )
  psi_lg = laguerre_gaussian_beam(sim_config, w0=2.0, p=0, l=0, z=1.0)
  psi_hg = hermite_gaussian_beam(sim_config, w0=2.0, n=0, m=0, z=1.0)
  assert psi_lg == pytest.approx(psi_hg, rel=1e-5, abs=1e-10)


def test_envelope_only_removes_carrier() -> None:
  """envelope_only omits exactly exp(1j * k * z)."""
  sim_config = SimulationConfig(
    nx=64, ny=64, dx=0.1, dy=0.1, dz=0.1, nz=10, wavelength=1.0, n0=1.5
  )
  z = 2.0
  psi_full = laguerre_gaussian_beam(sim_config, w0=1.0, p=0, l=1, z=z)
  psi_env = laguerre_gaussian_beam(
    sim_config, w0=1.0, p=0, l=1, z=z, envelope_only=True
  )
  reconstructed = psi_env * jnp.exp(1j * sim_config.k * z)
  assert psi_full == pytest.approx(reconstructed, rel=0, abs=1e-6)


def test_beams_are_continuous_through_z_zero(x64: None) -> None:
  """The q-parameter form has no special case at z = 0."""
  sim_config = SimulationConfig(
    nx=64, ny=64, dx=0.1, dy=0.1, dz=0.1, nz=10, wavelength=1.0
  )
  eps = 1e-9
  for beam, kwargs in [
    (gaussian_beam, dict(w0=1.5)),
    (laguerre_gaussian_beam, dict(w0=1.5, p=1, l=2)),
    (hermite_gaussian_beam, dict(w0=1.5, n=1, m=2)),
  ]:
    at_zero = beam(sim_config, z=0.0, envelope_only=True, **kwargs)
    just_after = beam(sim_config, z=eps, envelope_only=True, **kwargs)
    assert jnp.all(jnp.isfinite(jnp.abs(at_zero)))
    assert at_zero == pytest.approx(just_after, rel=1e-5, abs=1e-6)


def test_beams_are_jittable_and_vmappable_over_z() -> None:
  """No Python branching on z, so the generators trace and vectorize."""
  sim_config = SimulationConfig(
    nx=32, ny=32, dx=0.2, dy=0.2, dz=0.1, nz=10, wavelength=1.0
  )

  def make(z: float | jax.Array) -> jax.Array:
    return laguerre_gaussian_beam(
      sim_config, w0=1.5, p=0, l=1, z=z, envelope_only=True
    )

  zs = jnp.linspace(0.0, 2.0, 5)
  stacked = jax.vmap(make)(zs)
  assert stacked.shape == (5, 32, 32)
  assert jax.jit(make)(1.0) == pytest.approx(make(1.0), rel=1e-5, abs=1e-6)
  assert stacked[0] == pytest.approx(make(0.0), rel=1e-5, abs=1e-6)


# --------------------------------------------------------------------------
# Propagation.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("mode", [(0, 1), (1, 4), (0, -6), (1, 9)])
def test_lg_propagation_matches_solver(
  mode: tuple[int, int],
  x64: None,
) -> None:
  """Every LG mode propagated in vacuum matches its analytical envelope."""
  p, l = mode
  sim_config = SimulationConfig(
    nx=256, ny=256, dx=0.08, dy=0.08, dz=0.05, nz=40, wavelength=1.0
  )
  w0 = 1.5
  psi_0 = laguerre_gaussian_beam(sim_config, w0=w0, p=p, l=l, z=0.0)

  solver = ParaxialWaveSolver(
    sim_config, SolverConfig(method='spectral', stepper='split_step'),
    PMLConfig(width_x=20, width_y=20, strength=2.0),
  )
  psi_final, _ = solver.solve(psi_0, return_history=False)

  psi_analytical = laguerre_gaussian_beam(
    sim_config, w0=w0, p=p, l=l, z=sim_config.lz, envelope_only=True
  )
  rel_err = (jnp.linalg.norm(psi_final - psi_analytical)
             / jnp.linalg.norm(psi_analytical))
  assert rel_err < 1e-3, f"LG_{p},{l} rel err {rel_err}"


def test_lg_propagation_at_physical_wavelength(x64: None) -> None:
  """A wavelength where a spurious carrier would not cancel.

  With lambda = 1 and an integer propagation distance, exp(1j * k0 * lz) is a
  multiple of 2 pi and hides an incorrect refractive index convention. This
  configuration does not.
  """
  sim_config = SimulationConfig(
    nx=256, ny=256, dx=0.015, dy=0.015, dz=1.0, nz=250,
    wavelength=632.8e-7,
  )
  w0 = 3.0e-1
  psi_0 = laguerre_gaussian_beam(sim_config, w0, p=0, l=1, z=0.0)

  solver = ParaxialWaveSolver(
    sim_config, SolverConfig(method='spectral', stepper='split_step'),
    PMLConfig(width_x=20, width_y=20, strength=2.0),
  )
  psi_final, _ = solver.solve(psi_0, return_history=False)

  psi_analytical = laguerre_gaussian_beam(
    sim_config, w0, p=0, l=1, z=sim_config.lz, envelope_only=True
  )
  rel_err = (jnp.linalg.norm(psi_final - psi_analytical)
             / jnp.linalg.norm(psi_analytical))
  assert rel_err < 1e-4, f"rel err {rel_err}"


def test_hg_propagation_matches_solver(x64: None) -> None:
  sim_config = SimulationConfig(
    nx=256, ny=256, dx=0.08, dy=0.08, dz=0.05, nz=40, wavelength=1.0
  )
  w0 = 1.5
  psi_0 = hermite_gaussian_beam(sim_config, w0=w0, n=1, m=1, z=0.0)

  solver = ParaxialWaveSolver(
    sim_config, SolverConfig(method='spectral', stepper='split_step'),
    PMLConfig(width_x=20, width_y=20, strength=2.0),
  )
  psi_final, _ = solver.solve(psi_0, return_history=False)

  psi_analytical = hermite_gaussian_beam(
    sim_config, w0=w0, n=1, m=1, z=sim_config.lz, envelope_only=True
  )
  rel_err = (jnp.linalg.norm(psi_final - psi_analytical)
             / jnp.linalg.norm(psi_analytical))
  assert rel_err < 1e-3


@pytest.mark.parametrize("kx0,ky0", [(0.5, 0.0), (0.0, -0.8), (0.3, 0.4)])
def test_gaussian_beam_tilt_applies_a_linear_phase(
  kx0: float,
  ky0: float,
  x64: None,
) -> None:
  """kx0/ky0 add exp(1j*(kx0*x + ky0*y)) and leave the amplitude alone.

  The tilt arguments were reachable but untested; nothing else in the suite
  called gaussian_beam with a non-zero transverse wavenumber.
  """
  sim_config = SimulationConfig(
    nx=64, ny=64, dx=0.1, dy=0.1, dz=0.1, nz=4, wavelength=1.0
  )
  straight = gaussian_beam(sim_config, w0=1.5)
  tilted = gaussian_beam(sim_config, w0=1.5, kx0=kx0, ky0=ky0)

  assert jnp.abs(straight) == pytest.approx(
    jnp.abs(tilted), rel=1e-5, abs=1e-12,
  )

  x = jnp.arange(sim_config.nx) * sim_config.dx
  y = jnp.arange(sim_config.ny) * sim_config.dy
  expected = jnp.exp(1j * (kx0 * x[:, None] + ky0 * y[None, :]))
  assert tilted == pytest.approx(straight * expected, rel=1e-5, abs=1e-10)


def test_tilted_gaussian_matches_propagation(x64: None) -> None:
  """Away from the waist a tilted beam drifts and gains a uniform phase.

  Both tilts are nonzero and unequal, the grid is anisotropic and n0 is not
  one, so the drift k-vector, its axes and the background k are all checked.
  """
  sim_config = SimulationConfig(
    nx=160, ny=128, dx=0.3, dy=0.4, dz=2.0, nz=10, wavelength=1.0, n0=1.2
  )
  solver = ParaxialWaveSolver(
    sim_config, SolverConfig(method='spectral', stepper='split_step'),
    NO_PML,
  )
  beam = dict(w0=4.0, kx0=0.6, ky0=-0.4, x0=20.0, envelope_only=True)
  psi, _ = solver.solve(gaussian_beam(sim_config, **beam),
                        return_history=False)
  expected = gaussian_beam(sim_config, z=sim_config.lz, **beam)

  assert psi == pytest.approx(expected, rel=0, abs=1e-9)


def test_gaussian_beam_accepts_traced_tilt(x64: None) -> None:
  """The tilt can be differentiated, including at zero."""
  sim_config = SimulationConfig(
    nx=64, ny=64, dx=0.3, dy=0.3, dz=1.0, nz=1, wavelength=1.0
  )

  def drift(kx0: jax.Array) -> jax.Array:
    psi = gaussian_beam(sim_config, w0=2.0, z=3.0, kx0=kx0)
    x = jnp.arange(64)[:, None] * 0.3
    return jnp.sum(x * jnp.abs(psi)**2) / jnp.sum(jnp.abs(psi)**2)

  assert jax.grad(drift)(0.0) == pytest.approx(3.0 / sim_config.k, rel=1e-6)
