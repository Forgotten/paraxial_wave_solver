"""Warm starts preserve the solved system, residuals, and derivatives."""

import jax
import jax.numpy as jnp
import pytest

import paraxial_wave_solver as pws
from paraxial_wave_solver.src.linear_solvers import (
  LinearSolveResult,
  solve_linear_system,
)


@pytest.mark.parametrize('warm', [False, True])
def test_warm_start_dense_system_and_gradient(warm: bool, x64: None) -> None:
  matrix = jnp.array([[3+.2j, .1j, .2], [.1, 2-.4j, .3j], [.2j, .1, 4+.1j]])
  rhs = jnp.array([1+.2j, -.4j, .5])

  def objective(t: float | jax.Array) -> jax.Array:
    operator = matrix+t*jnp.eye(3)
    guess = .3*rhs*t if warm else None
    result = solve_linear_system(
      lambda v: operator @ v, rhs, x0=guess, rtol=1e-12
    )
    return jnp.real(jnp.vdot(rhs, result.solution))

  def expected(t: float | jax.Array) -> jax.Array:
    return jnp.real(jnp.vdot(rhs, jnp.linalg.solve(matrix+t*jnp.eye(3), rhs)))
  assert objective(.2) == pytest.approx(float(expected(.2)), abs=1e-12)
  assert jax.grad(objective)(.2) == pytest.approx(
    float(jax.grad(expected)(.2)), abs=1e-11,
  )


def test_exact_guess_and_failed_residual(x64: None) -> None:
  diagonal = jnp.array([1., 3., 7.])
  rhs = jnp.array([1.+1j, 2., 3.])
  result = solve_linear_system(lambda v: diagonal*v, rhs, x0=rhs/diagonal,
                               rtol=1e-12, restart=1, maxiter=1)
  assert result.converged
  assert result.solution == pytest.approx(rhs/diagonal, rel=1e-7, abs=1e-14)
  failed = solve_linear_system(lambda v: diagonal*v, rhs, x0=rhs,
                               rtol=1e-12, restart=1, maxiter=1)
  assert not failed.converged
  assert float(failed.relative_residual) > 1e-12


# ---------------------------------------------------------------------------
# Derivative solves: own tolerance, own residual check, transposed
# preconditioner.
# ---------------------------------------------------------------------------


def _derivative_problem(
  size: int = 12,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """A nonsymmetric system with a nonsymmetric, nearly exact inverse."""
  key_a, key_b, key_c = jax.random.split(jax.random.PRNGKey(3), 3)
  coupling = jax.random.normal(key_a, (size, size), complex)
  perturbation = jax.random.normal(key_b, (size, size), complex)
  rhs = jax.random.normal(key_c, (size,), complex)
  matrix = jnp.eye(size)*4+coupling
  return matrix, jnp.linalg.inv(matrix+.01*perturbation), rhs


@pytest.mark.parametrize('warm', [False, True])
@pytest.mark.parametrize('scale', [1e-30, 1e-8, 1., 1e8, 1e30])
def test_derivatives_are_linear_in_the_objective_scale(
  x64: None,
  warm: bool,
  scale: float,
) -> None:
  matrix, _, rhs = _derivative_problem()

  def objective(parameter: jax.Array, factor: float) -> jax.Array:
    solution = solve_linear_system(
      lambda v: matrix @ v+parameter*v, rhs, rtol=1e-10,
      x0=rhs/4 if warm else None,
    ).solution
    return factor*jnp.sum(jnp.real(solution))

  shifted = matrix+.1*jnp.eye(len(rhs))
  exact = -jnp.sum(jnp.real(
    jnp.linalg.solve(shifted, jnp.linalg.solve(shifted, rhs))))
  reverse = jax.grad(objective)(.1, scale)/scale
  _, forward = jax.jvp(lambda p: objective(p, 1.), (.1,), (scale,))
  assert float(reverse) == pytest.approx(float(exact), rel=1e-8)
  assert float(forward/scale) == pytest.approx(float(exact), rel=1e-8)


def test_objective_scale_does_not_underflow_in_float32() -> None:
  matrix, _, rhs = _derivative_problem()

  def objective(parameter: jax.Array, factor: float) -> jax.Array:
    solution = solve_linear_system(
      lambda v: matrix @ v+parameter*v, rhs, rtol=1e-5).solution
    return factor*jnp.sum(jnp.real(solution))

  reference = jax.grad(objective)(.1, 1.)
  for scale in (1e-25, 1e25):
    scaled = jax.grad(objective)(.1, scale)/scale
    assert float(scaled) == pytest.approx(float(reference), rel=1e-3)


def test_adjoint_solve_transposes_the_preconditioner(x64: None) -> None:
  # The inverse is accurate to about one percent, so a few iterations suffice
  # when it is transposed and do not when it is not.
  matrix, inverse, rhs = _derivative_problem()

  def objective(b: jax.Array) -> jax.Array:
    result = solve_linear_system(
      lambda v: matrix @ v, b, lambda v: inverse @ v, rtol=1e-6, maxiter=1,
      restart=5,
    )
    return jnp.sum(jnp.real(result.solution))

  gradient = jax.grad(objective)(rhs)
  exact = jnp.linalg.solve(matrix.T, jnp.ones(len(rhs), complex))
  assert gradient == pytest.approx(exact, abs=1e-5)


def test_unconverged_derivative_solves_return_nans(x64: None) -> None:
  # A diagonal system with the solution as initial guess converges without
  # iterating, while its derivative solves get one iteration and fail.
  diagonal = jnp.arange(1., 9.)+0j
  rhs = jnp.ones(8, complex)

  def objective(parameter: float | jax.Array) -> jax.Array:
    result = solve_linear_system(
      lambda v: diagonal*v*(1+parameter), rhs, x0=rhs/diagonal, rtol=1e-10,
      maxiter=1, restart=1,
    )
    return jnp.sum(jnp.real(result.solution))

  assert jnp.isfinite(objective(0.))
  assert jnp.isnan(jax.grad(objective)(0.))
  assert jnp.isnan(jax.jvp(objective, (0.,), (1.,))[1])


def test_second_derivative_matches_the_closed_form(x64: None) -> None:
  matrix, inverse, rhs = _derivative_problem()

  def objective(parameter: jax.Array) -> jax.Array:
    result = solve_linear_system(
      lambda v: matrix @ v+parameter*v, rhs, lambda v: inverse @ v,
      rtol=1e-11,
    )
    return jnp.sum(jnp.real(result.solution))

  resolvent = jnp.linalg.inv(matrix)
  exact = 2*jnp.sum(jnp.real(resolvent @ resolvent @ resolvent @ rhs))
  for second in (jax.grad(jax.grad(objective)), jax.hessian(objective)):
    assert float(second(0.)) == pytest.approx(float(exact), rel=1e-7)


@pytest.mark.parametrize('stepper', ['crank_nicolson', 'gauss4', 'radau5'])
def test_rejected_steps_do_not_report_zero_gradients(
  x64: None,
  stepper: str,
) -> None:
  x = jnp.arange(8.)
  profile = jnp.cos(x)[:, None]*jnp.sin(x)[None]
  solver = pws.ParaxialWaveSolver(
    pws.SimulationConfig(8, 8, 1., 1., 1., 1, 1.),
    pws.SolverConfig('spectral', stepper=stepper, linear_maxiter=1,
                     linear_restart=1, linear_rtol=1e-10),
    pws.PMLConfig(0, 0), lambda z, amplitude: amplitude*profile,
  )

  def power(amplitude: float | jax.Array) -> jax.Array:
    out, _ = solver.solve(jnp.ones((8, 8), complex), medium=amplitude,
                          return_history=False)
    return jnp.sum(jnp.abs(out)**2)

  assert jnp.isnan(power(.05))
  assert jnp.isnan(jax.grad(power)(.05))


@pytest.mark.parametrize('stepper', ['gauss4', 'radau5'])
def test_single_iteration_collocation_gradient(
  x64: None,
  stepper: str,
) -> None:
  # A transversely uniform medium makes the mean-medium reference exact, so
  # one iteration converges in both directions only if the adjoint transposes
  # the stage blocks.
  x = jnp.arange(8.)
  psi = jnp.exp(-((x[:, None]-3)**2+(x[None]-4)**2)/4)*(1+.3j)
  weight = jnp.sin(x[:, None]+2*x[None])
  solver = pws.ParaxialWaveSolver(
    pws.SimulationConfig(8, 8, 1., 1., 1., 1, 1.),
    pws.SolverConfig('spectral', stepper=stepper, linear_maxiter=1,
                     linear_restart=1, linear_warm_start=False,
                     stage_preconditioner='mean_medium'),
    pws.PMLConfig(0, 0), lambda z, amplitude: amplitude*(1+3*z),
  )

  def objective(amplitude: float | jax.Array) -> jax.Array:
    out, _ = solver.solve(psi, medium=amplitude, return_history=False)
    return jnp.sum(weight*jnp.real(out))

  h = 1e-5
  difference = (objective(.05+h)-objective(.05-h))/(2*h)
  assert float(jax.grad(objective)(.05)) == pytest.approx(
    float(difference), rel=1e-6)


# ---------------------------------------------------------------------------
# Stopping on the true residual.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('size', [1e-6, 1e-3, 1.])
def test_contracting_preconditioners_do_not_stop_the_solve_early(
  x64: None,
  size: float,
) -> None:
  # JAX's restart loop compares the preconditioned residual with the
  # unpreconditioned tolerance, so a contracting preconditioner stopped it
  # with cycles to spare and the residual check then rejected the result.
  matrix, inverse, rhs = _derivative_problem()

  def objective(b: jax.Array) -> tuple[jax.Array, LinearSolveResult]:
    result = solve_linear_system(
      lambda v: matrix @ v, b, lambda v: size*(inverse @ v), rtol=1e-9,
      restart=4,
    )
    return jnp.sum(jnp.real(result.solution)), result

  (_, result), gradient = jax.value_and_grad(objective, has_aux=True)(rhs)
  exact = jnp.linalg.solve(matrix.T, jnp.ones(len(rhs), complex))
  assert result.converged
  assert float(result.relative_residual) <= 1e-9
  assert result.solution == pytest.approx(jnp.linalg.solve(matrix, rhs),
                                          abs=1e-8)
  assert gradient == pytest.approx(exact, abs=1e-8)


@pytest.mark.parametrize('method', ['spectral', 'finite_difference'])
@pytest.mark.parametrize('stepper', ['crank_nicolson', 'gauss4', 'radau5'])
def test_default_tolerance_converges_in_float32_at_large_steps(
  stepper: str,
  method: str,
) -> None:
  # Steps of 2 cm used to return NaNs although the solves could converge.
  x = (jnp.arange(16)-8.)*2e-5
  psi = jnp.exp(-(x[:, None]**2+x[None]**2)/(1e-4)**2)
  solver = pws.ParaxialWaveSolver(
    pws.SimulationConfig(16, 16, 2e-5, 2e-5, 2e-2, 4, 632.8e-9),
    pws.SolverConfig(method, stepper=stepper), pws.PMLConfig(0, 0),
    lambda z, amplitude: amplitude*psi*(1+10*z),
  )

  def peak(amplitude: jax.Array) -> jax.Array:
    out, _ = solver.solve(psi, medium=amplitude, return_history=False)
    return jnp.abs(out[8, 8])**2

  value, gradient = jax.value_and_grad(peak)(3e-5)
  assert jnp.isfinite(value)
  assert jnp.isfinite(gradient)
