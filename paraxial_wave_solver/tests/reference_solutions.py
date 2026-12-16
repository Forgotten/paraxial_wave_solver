"""Independent ODE references with success and tolerance-refinement checks."""

from collections.abc import Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import OptimizeResult


def checked_solve_ivp(
  fun: Callable[[float, np.ndarray], np.ndarray],
  span: tuple[float, float],
  initial: np.ndarray,
  *,
  method: str,
  rtol: float,
  atol: float,
) -> OptimizeResult:
  """Reject failed or unresolved references before testing a production method.

  Integrate twice with independently chosen adaptive meshes. Callers still
  check convergence of the tested method, rather than treating this agreement
  as a rigorous ODE error bound.
  """
  coarse = solve_ivp(
    fun, span, initial, method=method, rtol=10 * rtol, atol=10 * atol
  )
  fine = solve_ivp(fun, span, initial, method=method, rtol=rtol, atol=atol)
  assert coarse.success, coarse.message
  assert fine.success, fine.message
  discrepancy = np.linalg.norm(coarse.y[:, -1]-fine.y[:, -1])
  fine.relative_uncertainty = discrepancy / max(
    np.linalg.norm(fine.y[:, -1]), 1e-300
  )
  assert fine.relative_uncertainty < 1e-11, fine.relative_uncertainty
  return fine
