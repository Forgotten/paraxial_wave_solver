"""Matrix-free complex linear solves shared by implicit propagation kernels."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres

from .config import Field
from .validation import reject_unless


class LinearSolveResult(NamedTuple):
  """Solution, relative residual, and convergence flag (all JAX arrays)."""

  solution: Field
  relative_residual: Field
  converged: Field


def solve_linear_system(
  matvec: Callable[[Field], Field],
  rhs: Field,
  preconditioner: Callable[[Field], Field] | None = None,
  *,
  x0: Field | None = None,
  rtol: float = 1e-6,
  maxiter: int = 50,
  restart: int = 20,
) -> LinearSolveResult:
  """Solves a complex system and checks its unpreconditioned residual.

  Differentiation is implicit: forward mode solves one further system with the
  same matrix, and reverse mode one with its transpose. Each of those solves
  starts from zero, measures its tolerance against its own right-hand side,
  and, for the transpose, uses the transposed preconditioner. Derivatives
  therefore do not depend on how the objective is scaled. A derivative solve
  that misses rtol, or 64 units of roundoff if that is larger, returns NaNs:
  it has no other channel through which to report the failure.

  Args:
    matvec: Linear operator, preserving the shape of rhs.
    rhs: Right-hand side, usually a transverse field.
    preconditioner: Approximate inverse, or None. It must be linear and
      traceable by JAX, which derives its transpose for reverse mode. Its
      product with matvec should not be much larger than the identity, or
      the iteration can stall and report failure.
    x0: Optional initial guess; it does not change the differentiated system.
    rtol: Relative residual tolerance, positive.
    maxiter: Maximum number of restart cycles, positive.
    restart: Krylov dimension per cycle, positive.

  Returns:
    A LinearSolveResult. On failure the candidate is returned for inspection;
    propagation kernels replace failed steps with NaNs rather than accepting
    an unconverged field. This behavior also works under jit and vmap. The
    relative residual describes the forward solve and carries no derivative.
  """
  if not 0 < rtol < 1:
    raise ValueError("rtol must lie strictly between zero and one.")
  for name, value in (('maxiter', maxiter), ('restart', restart)):
    if not isinstance(value, int) or value < 1:
      raise ValueError(f"{name} must be a positive integer.")

  def iterate(operator, b, inverse, guess=None):
    # JAX forms norms by squaring entries, which under- or overflows float32
    # for the very small or large cotangents of a scaled objective. A power of
    # two removes that without rounding the entries.
    _, exponent = jnp.frexp(jnp.max(jnp.abs(b)))
    scale = jnp.ldexp(jnp.ones((), b.real.dtype), exponent - 1)
    b = b / scale
    norm = jnp.linalg.norm(b)
    target = rtol * norm

    def precondition(field):
      return field if inverse is None else inverse(field)

    # One restart cycle per iteration, stopping on the true residual. With a
    # preconditioner, gmres itself compares the preconditioned residual with
    # the unpreconditioned tolerance and can stop short of it.
    def unfinished(state):
      _, _, size, cycle = state
      return (size > target) & (cycle < maxiter)

    def run_cycle(state):
      x, residual, size, cycle = state
      update, _ = gmres(
        lambda v: precondition(operator(v)), precondition(residual),
        tol=target / size, atol=0.0, maxiter=1, restart=min(restart, b.size),
        solve_method='incremental',
      )
      x = x + update
      residual = b - operator(x)
      return x, residual, jnp.linalg.norm(residual), cycle + 1

    x = (jnp.zeros_like(b) if guess is None
         else jnp.where(norm > 0, guess / scale, 0.0))
    residual = b if guess is None else b - operator(x)
    x, _, size, _ = jax.lax.while_loop(
      unfinished, run_cycle, (x, residual, jnp.linalg.norm(residual), 0)
    )
    return x * scale, size / jnp.where(norm > 0, norm, 1.0)

  def derivative_solve(operator, b, inverse):
    # In float32 the default rtol is close to the attainable residual, so the
    # last digits decide whether it is met. Only residuals above a roundoff
    # floor indicate a solve that failed to converge.
    x, relative = iterate(operator, b, inverse)
    floor = 64 * float(jnp.finfo(b.dtype).eps)
    return reject_unless(relative <= max(rtol, floor), x)

  if preconditioner is None:
    transposed = None
  else:
    def transposed(cotangent):
      return jax.linear_transpose(preconditioner, rhs)(cotangent)[0]

  # The forward solve and the derivative solves need different tolerances,
  # starting points and preconditioners. Differentiating gmres itself would
  # reuse those of the forward solve for all three.
  solution, relative = jax.lax.custom_root(
    lambda x: matvec(x) - rhs,
    jnp.zeros_like(rhs) if x0 is None else jax.lax.stop_gradient(x0),
    solve=lambda _, start: iterate(
      matvec, rhs, preconditioner, None if x0 is None else start
    ),
    tangent_solve=lambda linear, b: jax.lax.custom_linear_solve(
      linear, b,
      solve=lambda a, v: derivative_solve(a, v, preconditioner),
      transpose_solve=lambda a, v: derivative_solve(a, v, transposed),
    ),
    has_aux=True,
  )
  return LinearSolveResult(
    solution, relative, jnp.isfinite(relative) & (relative <= rtol),
  )
