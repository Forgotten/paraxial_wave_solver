"""Magnus order, matrix-free actions, and fixed-step gradients."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

import paraxial_wave_solver as pws
from paraxial_wave_solver.src.magnus import (
  exponential_action,
  exponential_plan,
)
from paraxial_wave_solver.tests.reference_solutions import (
  checked_solve_ivp as solve_ivp,
)


@pytest.mark.parametrize('scale', [.1, 3., 20.])
@pytest.mark.parametrize('backend', ['adaptive_taylor', 'fixed_taylor'])
def test_exponential_action_against_dense_nonnormal_matrix(
  scale: float,
  backend: str,
  x64: None,
) -> None:
  matrix = scale*np.array([[-1., 2j, 0.], [0., -.3, 1.], [0., 0., -2.]])
  field = jnp.array([1., 2j, -.3])
  actual = exponential_action(lambda u: jnp.asarray(matrix)@u, field,
                              np.linalg.norm(matrix, 2), backend=backend)
  assert actual == pytest.approx(expm(matrix)@field, rel=2e-12, abs=2e-13)


def test_exponential_capacity_and_zero(x64: None) -> None:
  field = jnp.ones(4, dtype=complex)
  assert np.all(np.isnan(exponential_action(
    lambda u: u, field, 3., 2, backend='fixed_taylor')))
  assert exponential_action(lambda u: 0*u, field, 0.) == pytest.approx(
    field, rel=0, abs=0,
  )
  assert exponential_action(lambda u: u, 0*field, 1.) == pytest.approx(
    0, rel=0, abs=0,
  )


@pytest.mark.parametrize('method', ['spectral', 'finite_difference'])
@pytest.mark.parametrize('absorber', [False, True])
def test_magnus_fourth_order_noncommuting_medium(
  method: str,
  absorber: bool,
  x64: None,
) -> None:
  n, length = 6, 1.2
  sim = pws.SimulationConfig(n, n, 1., 1., .1, 12, 1.)
  sc = pws.SolverConfig(method=method, stepper='magnus4')
  pml = pws.PMLConfig(1, 1, .15) if absorber else pws.PMLConfig(0, 0, 0.)
  x = np.arange(n)[:, None]
  medium = np.broadcast_to(.2*np.cos(2*np.pi*x/n), (n, n)).copy()
  initial = np.broadcast_to(1+.2*np.sin(2*np.pi*x/n), (n, n)).astype(complex)
  sigma = np.asarray(pws.ParaxialWaveSolver(sim, sc, pml).pml_profile)
  q = 2*np.pi*np.fft.fftfreq(n)
  symbol = -(q[:, None]**2+q[None, :]**2)

  def rhs(z: float, u: np.ndarray) -> np.ndarray:
    field = u.reshape(n, n)
    if method == 'spectral':
      lap = np.fft.ifft2(symbol*np.fft.fft2(field))
    else:
      lap = sum(np.roll(field, s, axis=a) for a in (0, 1) for s in (-1, 1))
      lap -= 4*field
    return (1j*lap/(2*sim.k)
            + (1j*sim.k0*(medium*np.cos(2*z)+.02j)-sigma)*field).ravel()

  reference_result = solve_ivp(
    rhs, (0, length), initial.ravel(), method='DOP853', rtol=2e-13, atol=2e-14
  )
  ref = reference_result.y[:, -1]
  errors = []
  for nz in (4, 8, 16):
    obj = pws.ParaxialWaveSolver(dataclasses.replace(sim, dz=length/nz, nz=nz),
                                 sc, pml, lambda z, m: m*jnp.cos(2*z)+.02j)
    field, _ = obj.solve(jnp.asarray(initial), medium=jnp.asarray(medium),
                         return_history=False)
    errors.append(np.linalg.norm(np.asarray(field).ravel()-ref)/np.linalg.norm(ref))
  assert min(errors) > 100*reference_result.relative_uncertainty
  rates = np.log2(np.array(errors[:-1])/errors[1:])
  assert np.all((rates > 3.8) & (rates < 4.2)), (errors, rates)


def test_gradient_overrides_and_history(x64: None) -> None:
  sim = pws.SimulationConfig(6, 6, 1., 1., .1, 4, 1.)
  obj = pws.ParaxialWaveSolver(
    sim, pws.SolverConfig(method='spectral', stepper='magnus4'),
    pws.PMLConfig(0, 0, 0.), lambda z, m: m*jnp.cos(z),
  )
  field = jnp.ones((6, 6), dtype=complex)

  def loss(a: float | jax.Array) -> jax.Array:
    operators = obj.build_operators({'dz': a*.1, 'k0': a*6.})
    out, zs = obj.solve(field, z_0=.2, medium=a*.2, operators=operators,
                        observable_fn=lambda f, z: z)
    return jnp.real(out[0, 0])+jnp.sum(zs)

  eps = 1e-5
  expected = (loss(1+eps)-loss(1-eps))/(2*eps)
  assert float(jax.grad(loss)(1.)) == pytest.approx(float(expected), rel=1e-7)
  out, _ = obj.solve(field, medium=.2)
  exact = np.exp(1j*sim.k0*.2*np.sin(sim.lz))
  assert out == pytest.approx(exact, rel=1e-7, abs=2e-8)


def test_magnus_rejects_nonlinear_and_stretched_models() -> None:
  sim = pws.SimulationConfig(6, 6, 1., 1., .1, 4, 1.)
  sc = pws.SolverConfig(method='spectral', stepper='magnus4')
  with pytest.raises(ValueError, match='n2=0'):
    pws.ParaxialWaveSolver(dataclasses.replace(sim, n2=.1), sc,
                           pws.PMLConfig(0, 0))
  with pytest.raises(ValueError, match='stretching'):
    pws.ParaxialWaveSolver(
      sim, sc, pws.PMLConfig(1, 1, use_complex_stretching=True)
    )
  with pytest.raises(ValueError, match='exponential_max_substeps'):
    pws.SolverConfig(
      method='spectral', stepper='magnus4', exponential_max_substeps=0
    )


def test_selected_cost_and_remainder_budget(x64: None) -> None:
  import math

  for bound in (.01, .1, 1., 3., 20., 100.):
    plan = exponential_plan(bound)
    fixed = exponential_plan(bound, backend='fixed_taylor')
    assert plan.valid
    assert int(plan.operator_evaluations) < int(fixed.operator_evaluations)
    theta = bound/int(plan.substeps)
    tail = (math.exp(theta)*theta**(int(plan.degree)+1)
            / math.factorial(int(plan.degree)+1))
    assert tail <= 1e-12/256*(1+1e-12)
  assert not exponential_plan(1e10, max_substeps=1).valid
  # A zero generator still needs one action, to carry its derivative.
  assert exponential_plan(0.).substeps == 1


def test_action_tolerance_refinement(x64: None) -> None:
  matrix = jnp.array([[0., 1j], [1j, 0.]])
  field = jnp.array([1., .3j])
  exact = expm(np.asarray(matrix))@field
  errors = []
  for tolerance in (1e-2, 1e-6, 1e-12):
    result = exponential_action(
      lambda v: matrix @ v, field, 1.0, 1, rtol=tolerance
    )
    errors.append(np.linalg.norm(np.asarray(result)-exact))
  assert np.all(np.diff(errors) < 0), errors
  assert errors[-1] < 1e-12 and errors[-1] < errors[0]/1000, errors


def test_action_selection_gradient_and_float32(x64: None) -> None:
  field = jnp.array([1., .3j])
  def objective(a: jax.Array) -> jax.Array:
    return jnp.real(exponential_action(lambda v: 1j*a*v, field, jnp.abs(a))[0])
  assert float(jax.grad(objective)(1.3)) == pytest.approx(
    -np.sin(1.3), abs=1e-12)
  field32 = jnp.ones(4, dtype=jnp.complex64)
  actual = exponential_action(
    lambda v: 2j * v, field32, jnp.float32(2), rtol=1e-6
  )
  assert actual == pytest.approx(np.exp(2j), rel=1e-7, abs=2e-6)
  for kwargs in ({'exponential_rtol': 0}, {'exponential_backend': 'unknown'}):
    with pytest.raises(ValueError):
      pws.SolverConfig(method='spectral', stepper='magnus4', **kwargs)


@pytest.mark.parametrize('backend', ['adaptive_taylor', 'fixed_taylor'])
def test_zero_generator_keeps_its_derivative(backend: str, x64: None) -> None:
  """At a = 0, d/da exp(a B) v = B v although exp(0) v = v."""
  matrix = jnp.array([[0., 2j, 0.], [1., -.3, 1.], [0., .5, -2.]])
  field = jnp.array([1., 2j, -.3])

  def action(a: jax.Array) -> jax.Array:
    bound = jnp.abs(a)*jnp.linalg.norm(matrix)
    return exponential_action(lambda u: a*(matrix@u), field, bound,
                              backend=backend)

  value, derivative = jax.jvp(action, (0.,), (1.,))
  assert value == pytest.approx(field, rel=0, abs=0)
  assert derivative == pytest.approx(matrix@field, rel=1e-14, abs=1e-14)


def test_single_cell_index_gradient_at_zero(x64: None) -> None:
  """A single cell has no diffraction, so the generator vanishes."""
  sim = pws.SimulationConfig(1, 1, 1., 1., .1, 1, 1.)
  solver = pws.ParaxialWaveSolver(
    sim, pws.SolverConfig(method='spectral', stepper='magnus4'),
    pws.PMLConfig(0, 0), lambda z, m: m,
  )

  def imaginary_part(index: jax.Array) -> jax.Array:
    out, _ = solver.solve(jnp.ones((1, 1), dtype=complex), medium=index,
                          return_history=False)
    return out[0, 0].imag

  assert jax.grad(imaginary_part)(0.) == pytest.approx(sim.k0*sim.dz,
                                                       rel=1e-12)
