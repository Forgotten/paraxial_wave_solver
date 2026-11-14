"""Warm starts preserve the solved system, residual contract, and derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from paraxial_wave_solver.src.linear_solvers import solve_linear_system


@pytest.mark.parametrize('warm', [False, True])
def test_warm_start_dense_system_and_gradient(warm, x64):
  matrix = jnp.array([[3+.2j, .1j, .2], [.1, 2-.4j, .3j], [.2j, .1, 4+.1j]])
  rhs = jnp.array([1+.2j, -.4j, .5])

  def objective(t):
    operator = matrix+t*jnp.eye(3)
    guess = .3*rhs*t if warm else None
    result = solve_linear_system(lambda v: operator@v, rhs, x0=guess, rtol=1e-12)
    return jnp.real(jnp.vdot(rhs, result.solution))

  def expected(t):
    return jnp.real(jnp.vdot(rhs, jnp.linalg.solve(matrix+t*jnp.eye(3), rhs)))
  assert objective(.2) == pytest.approx(float(expected(.2)), abs=1e-12)
  assert jax.grad(objective)(.2) == pytest.approx(
    float(jax.grad(expected)(.2)), abs=1e-11,
  )


def test_exact_guess_and_failed_residual(x64):
  diagonal = jnp.array([1., 3., 7.])
  rhs = jnp.array([1.+1j, 2., 3.])
  result = solve_linear_system(lambda v: diagonal*v, rhs, x0=rhs/diagonal,
                               rtol=1e-12, restart=1, maxiter=1)
  assert result.converged
  np.testing.assert_allclose(result.solution, rhs/diagonal, atol=1e-14)
  failed = solve_linear_system(lambda v: diagonal*v, rhs, x0=rhs,
                               rtol=1e-12, restart=1, maxiter=1)
  assert not failed.converged
  assert float(failed.relative_residual) > 1e-12
