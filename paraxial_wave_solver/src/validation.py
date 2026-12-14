"""Input checks and failure marking shared by the solver and its kernels.

Concrete invalid input raises. Conditions known only inside a compiled
computation cannot raise, so they mark the field with NaNs instead.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .config import Field

# Coordinate spacings per step below which stage nodes are no longer distinct.
# The closest pair of nodes is the first Radau stage, 0.155 * dz into the step.
_SPACINGS_PER_STEP = 8


def is_traced(*values: Any) -> bool:
  """Whether any value is known only inside a JAX transformation."""
  return any(isinstance(v, jax.core.Tracer) for v in values)


def reject_unless(valid: Field, field: Field) -> Field:
  """Returns field unchanged when valid, and NaNs otherwise.

  The marker multiplies the field rather than replacing it through
  `jnp.where`, whose cotangent is zero on the rejected branch: a failed solve
  would then report a gradient of exactly zero.
  """
  return field * jnp.where(valid, 1.0, jnp.nan)


def working_field(psi: Any) -> Field:
  """Promotes a field to the complex dtype of the active JAX precision.

  Operators and coordinates are built in the default precision, so a field in
  a narrower or real dtype would change type during the march.
  """
  psi = jnp.asarray(psi)
  default = jax.dtypes.canonicalize_dtype(np.complex128)
  return psi.astype(jnp.promote_types(psi.dtype, default))


def check_field_shape(psi: Any, sim_config: Any) -> None:
  """Raises unless psi is a single field on the transverse grid."""
  expected = (sim_config.nx, sim_config.ny)
  if jnp.shape(psi) != expected:
    raise ValueError(
      f"psi_0 must match the transverse grid: expected shape {expected}, got "
      f"{jnp.shape(psi)}. Use jax.vmap over a batch of fields."
    )


def step_is_resolved(
  z: Any, step: Any, dtype: Any, spacings: int = _SPACINGS_PER_STEP,
) -> Any:
  """Whether dtype separates coordinates near z to within step / spacings.

  Operates on concrete or traced values.
  """
  return spacings * float(jnp.finfo(dtype).eps) * abs(z) <= abs(step)


def depends_on_coordinate(delta_n_fn: Any, medium: Any) -> bool:
  """Whether delta_n_fn reads its z argument, conservatively.

  A medium that ignores z cannot be affected by coordinate roundoff.
  """
  if delta_n_fn is None:
    return False
  jaxpr = jax.make_jaxpr(delta_n_fn)(0.0, medium).jaxpr
  z = jaxpr.invars[0]
  used = [v for equation in jaxpr.eqns for v in equation.invars]
  return any(v is z for v in (*used, *jaxpr.outvars))


def unresolved_message(z: Any, step: Any, dtype: Any) -> str:
  """Describes a propagation coordinate too coarse for the step."""
  spacing = float(np.spacing(np.asarray(abs(z), dtype=dtype)))
  return (
    f"The propagation coordinate is not resolved: {np.dtype(dtype).name} "
    f"values near z={float(z):.6g} are {spacing:.3g} apart, too coarse for a "
    f"step of {float(step):.3g}. Call enable_x64(), or measure z from a "
    "nearer origin."
  )
