from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest

from paraxial_wave_solver.src.operators import (
  get_spectral_k_grids,
  laplacian_fd,
  laplacian_fd_9point,
  laplacian_spectral,
)


def test_laplacian_spectral_gaussian(x64: None) -> None:
  """Test the spectral Laplacian against the analytical Gaussian derivative."""
  nx, ny = 128, 128
  dx, dy = 0.1, 0.1
  x = jnp.arange(nx) * dx
  y = jnp.arange(ny) * dy
  X, Y = jnp.meshgrid(x, y, indexing='ij')

  x0, y0 = nx * dx / 2, ny * dy / 2
  sigma = 0.5  # Small enough that the Gaussian decays before the boundary.

  psi = jnp.exp(-((X - x0)**2 + (Y - y0)**2) / (2 * sigma**2))

  # d2/dx2 exp(-x^2 / 2s^2) = (x^2 / s^4 - 1 / s^2) exp(...).
  lap_analytical = (
    ((X - x0)**2 / sigma**4 - 1 / sigma**2) * psi
    + ((Y - y0)**2 / sigma**4 - 1 / sigma**2) * psi
  )

  kx, ky = get_spectral_k_grids(nx, ny, dx, dy)
  lap_num = laplacian_spectral(psi, kx, ky)

  err = (jnp.linalg.norm(lap_num - lap_analytical)
         / jnp.linalg.norm(lap_analytical))
  assert err < 1e-5


@pytest.mark.parametrize("order", [2, 4, 6])
def test_laplacian_fd_convergence_order(order: int, x64: None) -> None:
  """Test that each FD stencil converges at its nominal order."""
  errors = []
  dxs = [0.2, 0.1, 0.05]

  for dx in dxs:
    nx = int(10 / dx)
    x = jnp.arange(nx) * dx
    psi_1d = jnp.sin(2 * jnp.pi * x / 10)  # Periodic on the domain.
    psi = jnp.outer(psi_1d, psi_1d)

    k = 2 * jnp.pi / 10
    lap_analytical = -2 * k**2 * psi
    lap_num = laplacian_fd(psi, dx, dx, order)

    errors.append(
      jnp.linalg.norm(lap_num - lap_analytical)
      / jnp.linalg.norm(lap_analytical)
    )

  rate = jnp.log(errors[0] / errors[1]) / jnp.log(dxs[0] / dxs[1])
  assert rate > order - 1.0, f"order {order}: measured rate {rate}"


def test_laplacian_9point_convergence_order(x64: None) -> None:
  """The compact 9-point stencil is 2nd order accurate but more isotropic."""
  errors = []
  dxs = [0.2, 0.1, 0.05]

  for dx in dxs:
    nx = int(10 / dx)
    x = jnp.arange(nx) * dx
    psi_1d = jnp.sin(2 * jnp.pi * x / 10)
    psi = jnp.outer(psi_1d, psi_1d)

    k = 2 * jnp.pi / 10
    lap_analytical = -2 * k**2 * psi
    lap_num = laplacian_fd_9point(psi, dx, dx)

    errors.append(
      jnp.linalg.norm(lap_num - lap_analytical)
      / jnp.linalg.norm(lap_analytical)
    )

  rate = jnp.log(errors[0] / errors[1]) / jnp.log(dxs[0] / dxs[1])
  assert rate > 1.0


def test_laplacian_fd_rejects_unknown_order() -> None:
  """An unsupported stencil order is reported rather than silently ignored."""
  field = jnp.zeros((8, 8))
  with pytest.raises(ValueError, match="Unsupported FD order"):
    laplacian_fd(field, 0.1, 0.1, order=3)


def test_9point_requires_equal_spacing() -> None:
  """The compact stencil is only isotropic for dx == dy, and says so."""
  field = jnp.zeros((8, 8))
  with pytest.raises(ValueError, match="dx == dy"):
    laplacian_fd_9point(field, 0.1, 0.2)


def test_9point_rejects_stretching() -> None:
  """Coordinate stretching is unimplemented for the compact stencil."""
  field = jnp.zeros((8, 8))
  params = {'sx': jnp.ones((8, 1)), 'sy': jnp.ones((1, 8)),
            'sx_prime': jnp.zeros((8, 1)), 'sy_prime': jnp.zeros((1, 8))}
  with pytest.raises(NotImplementedError, match="coordinate stretching"):
    laplacian_fd_9point(field, 0.1, 0.1, params)


def test_9point_stencil_is_more_isotropic_than_the_5_point(x64: None) -> None:
  """The compact stencil's whole purpose: a direction-independent error.

  Both stencils are 2nd order, so a convergence-rate test cannot tell them
  apart, and a loose end-to-end accuracy check does not either. What the
  cross term buys is isotropy, and that is what this measures: the symbol
  error at fixed |k| should barely vary with direction.

  Integer mode numbers make each plane wave exactly periodic on the grid, so
  lap(f)/f is the exact symbol with no wraparound contamination, and the
  Pythagorean set below gives four directions at identical |k|.
  """
  n, h = 60, 0.2
  length = n * h
  x = jnp.arange(n) * h
  modes = [(5, 0), (4, 3), (3, 4), (0, 5)]      # |m| = 5 for every pair.

  def symbol_spread(operator: Callable[..., jax.Array]) -> float:
    errors = []
    for mx, my in modes:
      kx = 2 * jnp.pi * mx / length
      ky = 2 * jnp.pi * my / length
      wave = jnp.exp(1j * (kx * x[:, None] + ky * x[None, :]))
      symbol = (operator(wave, h, h) / wave)[0, 0].real
      k_squared = float(kx**2 + ky**2)
      errors.append(abs(float(symbol) + k_squared) / k_squared)
    return max(errors) - min(errors)

  five_point = symbol_spread(lambda f, a, b: laplacian_fd(f, a, b, 2))
  nine_point = symbol_spread(laplacian_fd_9point)

  assert nine_point < five_point / 5, (
    f"9-point spread {nine_point:.2e} is not decisively below the 5-point "
    f"spread {five_point:.2e}; the cross term is not doing its job"
  )
