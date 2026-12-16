"""Sample accuracy, regularity, sample gradients, and one-sided interfaces."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

import paraxial_wave_solver as pws


def test_nonuniform_cubic_matches_independent_spline_and_c2(x64: None) -> None:
  z = np.array([0., .1, .4, .7, 1.])
  values = np.exp(z)*(1+.2j)
  medium = pws.make_sampled_medium(z, values)
  reference = CubicSpline(z, values)
  queries = np.linspace(0, 1, 31)
  actual = jax.jit(jax.vmap(pws.sample_medium, in_axes=(0, None)))(
    queries, medium
  )
  assert actual == pytest.approx(reference(queries), rel=1e-7, abs=2e-14)
  coefficients = np.asarray(medium.coefficients)
  h = np.diff(z)[:-1]
  # Match value, slope, and second derivative at every interior knot.
  a, b, c, d = coefficients[:-1].T
  assert a+h*(b+h*(c+h*d)) == pytest.approx(
    coefficients[1:, 0], rel=1e-7, abs=1e-14,
  )
  assert b+2*c*h+3*d*h*h == pytest.approx(
    coefficients[1:, 1], rel=1e-7, abs=1e-14,
  )
  assert 2*c+6*d*h == pytest.approx(2*coefficients[1:, 2], rel=1e-7, abs=1e-14)


@pytest.mark.parametrize('kind,order', [('linear', 2), ('cubic', 4)])
def test_sample_grid_convergence(kind: str, order: int, x64: None) -> None:
  errors = []
  query = np.linspace(0, 1, 1001)
  for intervals in (8, 16, 32):
    z = np.linspace(0, 1, intervals+1)
    medium = pws.make_sampled_medium(z, np.exp(z), kind)
    actual = jax.vmap(pws.sample_medium, in_axes=(0, None))(query, medium)
    errors.append(np.max(np.abs(actual-np.exp(query))))
  rates = np.log2(np.array(errors[:-1])/errors[1:])
  assert rates == pytest.approx(order, abs=.25), (errors, rates)


def test_sample_gradients_and_invalid_inputs(x64: None) -> None:
  z = np.linspace(0, 1, 5)
  values = jnp.exp(jnp.asarray(z))
  def objective(v: jax.Array) -> jax.Array:
    return pws.sample_medium(.37, pws.make_sampled_medium(z, v))
  direction = jnp.arange(5.)
  eps = 1e-5
  expected = (objective(values+eps*direction)
              - objective(values-eps*direction))/(2*eps)
  directional = jnp.dot(jax.grad(objective)(values), direction)
  assert float(directional) == pytest.approx(float(expected), rel=1e-9)
  medium = pws.make_sampled_medium(z, values)
  assert np.isnan(pws.sample_medium(-.01, medium))
  assert np.isnan(pws.sample_medium(1.01, medium))
  for knots in ([0, 0, 1, 2], [0, 1, np.nan, 2], [0, 1]):
    with pytest.raises(ValueError):
      pws.make_sampled_medium(knots, np.ones(len(knots)))
  with pytest.raises(ValueError, match='dimension'):
    pws.make_sampled_medium(z, np.ones(4))


@pytest.mark.parametrize('stepper', ['etdrk4', 'radau5'])
def test_layered_media_endpoint_sampling(stepper: str, x64: None) -> None:
  sim = pws.SimulationConfig(4, 4, 1., 1., .6, 2, 1.)
  solver = pws.ParaxialWaveSolver(
    sim,
    pws.SolverConfig(method='spectral', stepper=stepper, linear_rtol=1e-12),
    pws.PMLConfig(0, 0),
    lambda z, medium: medium,
  )
  boundaries = [.2, .63, 1.4]
  indices = [.3+.01j, -.2+.02j]
  result = solver.solve_segments(
    jnp.ones((4, 4), dtype=complex), boundaries, indices,
    config=pws.AdaptiveConfig(rtol=1e-9, atol=1e-11),
  )
  phases = sim.k0*np.cumsum(np.array(indices)*np.diff(boundaries))
  assert result.history[1:, 0, 0] == pytest.approx(
    np.exp(1j*phases), rel=1e-7, abs=1e-7,
  )
  assert result.z == pytest.approx(boundaries, rel=0, abs=0)
  assert sum(result.step_sizes) == pytest.approx(1.2)


def test_mandatory_stops_do_not_add_history(x64: None) -> None:
  sim = pws.SimulationConfig(4, 4, 1., 1., .5, 2, 1.)
  solver = pws.ParaxialWaveSolver(
    sim,
    pws.SolverConfig(method='spectral', stepper='etdrk4'),
    pws.PMLConfig(0, 0),
  )
  result = solver.solve_adaptive(jnp.ones((4, 4), dtype=complex),
                                 stop_z=[.13, .71])
  assert result.z == pytest.approx([1.], rel=0, abs=0)
  for stop in (.13, .71, 1.):
    assert np.min(np.abs(np.cumsum(result.step_sizes)-stop)) < 1e-14
  with pytest.raises(ValueError, match='stop_z'):
    solver.solve_adaptive(jnp.ones((4, 4)), stop_z=[.5, .1])


def test_propagation_converges_with_sample_refinement(x64: None) -> None:
  sim = pws.SimulationConfig(4, 4, 1., 1., .2, 5, 1.)
  solver = pws.ParaxialWaveSolver(
    sim, pws.SolverConfig(method='spectral', stepper='magnus4'),
    pws.PMLConfig(0, 0), pws.sample_medium,
  )
  errors = []
  exact = np.exp(1j*sim.k0*.1*(np.e-1))
  for intervals in (4, 8, 16):
    z = np.linspace(0, 1, intervals+1)
    medium = pws.make_sampled_medium(z, .1*np.exp(z))
    result = solver.solve_adaptive(
      jnp.ones((4, 4), dtype=complex), medium=medium, stop_z=z,
      config=pws.AdaptiveConfig(rtol=1e-11, atol=1e-13),
    )
    errors.append(float(jnp.abs(result.field[0, 0]-exact)))
  assert errors[-1] < errors[0]/100, errors
  assert np.all(np.diff(errors) < 0), errors


@pytest.mark.parametrize('stepper', ['rk4', 'etdrk4', 'radau5'])
@pytest.mark.parametrize('nz', [7, 13, 15])
@pytest.mark.parametrize('z_0', [0., 10.])
def test_endpoint_stage_roundoff_is_not_out_of_domain(
  stepper: str,
  nz: int,
  z_0: float,
) -> None:
  """Stages at the last knot survive float32 coordinate roundoff.

  These steppers evaluate the medium at the end of each step. Seven steps
  over [0, 1] put the last such stage at 1.000000119, one unit of roundoff
  past the final knot.
  """
  sim = pws.SimulationConfig(4, 4, 1., 1., 1/nz, nz, 1.)
  solver = pws.ParaxialWaveSolver(
    sim, pws.SolverConfig(method='spectral', stepper=stepper),
    pws.PMLConfig(0, 0), pws.sample_medium,
  )
  medium = pws.make_sampled_medium(z_0+np.linspace(0., 1., 5),
                                   jnp.full(5, .01))
  out, _ = solver.solve(jnp.ones((4, 4), dtype=jnp.complex64), z_0=z_0,
                        medium=medium, return_history=False)
  assert out == pytest.approx(np.exp(1j*sim.k0*.01), rel=0, abs=2e-5)


@pytest.mark.parametrize('kind', ['linear', 'cubic'])
def test_endpoint_allowance_is_limited_to_roundoff(kind: str) -> None:
  """Anything beyond a few units of roundoff is still rejected."""
  medium = pws.make_sampled_medium(np.linspace(1., 2., 5), jnp.arange(5.),
                                   kind)
  one_ulp = np.spacing(np.float32(2.))
  inside = jnp.array([1.-one_ulp, 1., 2., 2.+one_ulp], jnp.float32)
  outside = jnp.array([1.-1e-5, 2.+1e-5], jnp.float32)

  def sample(z: jax.Array) -> jax.Array:
    return pws.sample_medium(z, medium)

  assert jax.vmap(sample)(inside) == pytest.approx([0, 0, 4, 4], abs=1e-5)
  assert np.all(np.isnan(jax.vmap(sample)(outside)))
  # The slope is preserved inside the allowance.
  assert jax.grad(sample)(inside[-1]) == pytest.approx(4., abs=1e-4)


@pytest.mark.parametrize('kind', ['linear', 'cubic'])
@pytest.mark.parametrize('spacing', [1., 10.])
def test_knots_must_stay_distinct_in_the_active_precision(
  kind: str,
  spacing: float,
) -> None:
  # Float32 values near 1e8 are 8 apart: unit spacings merge, and spacings of
  # ten survive as 8 or 16.
  with pytest.raises(ValueError, match='enable_x64'):
    pws.make_sampled_medium(1e8+spacing*np.arange(4.), np.arange(4.), kind)


@pytest.mark.parametrize('kind', ['linear', 'cubic'])
def test_representable_distant_knots_are_accepted(kind: str) -> None:
  knots = 1e8+64*np.arange(5.)
  medium = pws.make_sampled_medium(knots, np.arange(5.), kind)
  assert float(pws.sample_medium(1e8+96, medium)) == pytest.approx(1.5)


def test_float64_accepts_unit_spacings_at_a_distance(x64: None) -> None:
  medium = pws.make_sampled_medium(1e8+np.arange(4.), np.arange(4.))
  assert float(pws.sample_medium(1e8+1.5, medium)) == pytest.approx(1.5)
