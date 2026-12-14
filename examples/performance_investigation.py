"""Reproducible precision and CPU cost investigation.

No production default is changed by running it.

References solve separable, genuinely two-dimensional linear problems using
independent SciPy integration (paraxial) or eigendecomposition (full-index).
Timings exclude construction, reference generation, compilation, and transfers.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh

import paraxial_wave_solver as pws

# JAX moved this context manager to its public namespace in newer releases.
precision_context = getattr(jax, "enable_x64", None)
if precision_context is None:
  from jax.experimental import enable_x64 as precision_context

METHODS = (
  "split_step",
  "yoshida4",
  "rk4",
  "fd_rk4",
  "etdrk4",
  "crank_nicolson",
  "fd_cn",
  "magnus4",
  "gauss4",
  "radau5",
  "lanczos",
  "pade",
)


def reference_problem(n, method, length=0.8):
  """Independent fixed-grid references for the root and paraxial models.

  The two models are kept separate.
  """
  dx, k = 0.25, 2 * np.pi
  x = np.arange(n)
  q = 2 * np.pi * np.fft.fftfreq(n, d=dx)
  symbol = -q * q
  if method.startswith("fd_"):
    theta = q * dx
    symbol = (-2 * np.cos(2 * theta) + 32 * np.cos(theta) - 30) / (
      12 * dx * dx
    )
  vx, vy = 0.12 * np.cos(2 * np.pi * x / n), 0.07 * np.sin(4 * np.pi * x / n)
  fx = (1 + 0.2 * np.sin(2 * np.pi * x / n)) * np.exp(2j * np.pi * x / n)
  fy = (1 + 0.1 * np.cos(4 * np.pi * x / n)) * np.exp(-2j * np.pi * x / n)
  root = method in ("pade", "lanczos")
  if root:
    # H=Lx+Ly+k²(1+vx(x))², initial y is a single Fourier mode.
    fy = np.exp(-2j * np.pi * x / n)
    lap = np.fft.ifft(symbol[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0)
    values, vectors = eigh(
      lap + np.diag(k * k * (1 + vx) ** 2) + symbol[1] * np.eye(n)
    )
    final_x = vectors @ (
      np.exp(1j * length * (np.sqrt(values + 0j) - k))
      * (vectors.conj().T @ fx)
    )
    return fx[:, None] * fy, (vx, np.zeros(n)), final_x[:, None] * fy, 0.0

  def integrate(initial, potential, frequency, tolerance):
    def rhs(z, field):
      return (
        1j * np.fft.ifft(symbol * np.fft.fft(field)) / (2 * k)
        + 1j * k * potential * np.cos(frequency * z) * field
      )

    result = solve_ivp(rhs, (0.0, length), initial, method="DOP853",
                       rtol=tolerance, atol=tolerance / 10)
    if not result.success:
      raise RuntimeError(result.message)
    return result.y[:, -1]

  references = []
  for tolerance in (2e-12, 2e-13):
    a = integrate(fx, vx, 1.0, tolerance)
    b = integrate(fy, vy, 1.3, tolerance)
    references.append(a[:, None] * b)
  uncertainty = np.linalg.norm(references[1] - references[0]) / np.linalg.norm(
    references[1]
  )
  if uncertainty > 1e-10:
    raise RuntimeError(f"Unresolved reference: {uncertainty}")
  return fx[:, None] * fy, (vx, vy), references[1], float(uncertainty)


def measure(
  method,
  n,
  nz,
  precision,
  repeats=5,
  trace_dir=None,
  linear_rtol=None,
  history=False,
  restart=20,
  krylov_dim=32,
):
  """Return explicit failures and the actual output dtype.

  Precision is never silently promoted.
  """
  row = dict(method=method, n=n, nz=nz, precision=precision, history=history)
  if method == "pade" and precision == 32:
    return dict(row, status="unsupported: production Padé requires x64")
  initial, media, exact, uncertainty = reference_problem(n, method)
  with precision_context(precision == 64):
    dtype = np.complex64 if precision == 32 else np.complex128
    real = np.float32 if precision == 32 else np.float64
    sim = pws.SimulationConfig(n, n, 0.25, 0.25, 0.8 / nz, nz, 1.0)
    stepper = {
      "yoshida4": "split_step",
      "fd_rk4": "rk4",
      "fd_cn": "crank_nicolson",
    }.get(method, method)
    tolerance = (
      (2e-5 if precision == 32 else 1e-11)
      if linear_rtol is None
      else linear_rtol
    )
    sc = pws.SolverConfig(
      method="finite_difference" if method.startswith("fd_") else "spectral",
      fd_order=4,
      stepper=stepper,
      splitting_order=4 if method == "yoshida4" else 2,
      propagator="helmholtz" if method in ("lanczos", "pade") else "paraxial",
      linear_rtol=tolerance,
      linear_restart=restart,
      krylov_dim=min(krylov_dim, n * n),
      krylov_rtol=2e-5 if precision == 32 else 1e-9,
      exponential_rtol=1e-6 if precision == 32 else 1e-12,
      pade_order=6,
    )

    def index(z, data):
      if method in ("lanczos", "pade"):
        return data[0][:, None]
      return data[0][:, None] * jnp.cos(z) + data[1][None, :] * jnp.cos(
        1.3 * z
      )

    obj = pws.ParaxialWaveSolver(sim, sc, pws.PMLConfig(0, 0), index)
    field = jnp.asarray(initial.astype(dtype))
    medium = tuple(jnp.asarray(m.astype(real)) for m in media)

    def run(field, medium):
      return obj.solve(
        field, medium=medium, return_history=history, checkpoint=False
      )

    jax.block_until_ready((field, medium))
    start = time.perf_counter()
    compiled = jax.jit(run).lower(field, medium).compile()
    row["compile_seconds"] = time.perf_counter() - start
    jax.block_until_ready(compiled(field, medium))
    durations = []
    for _ in range(repeats):
      start = time.perf_counter()
      result = jax.block_until_ready(compiled(field, medium))
      durations.append(time.perf_counter() - start)
    if trace_dir is not None:
      path = str(Path(trace_dir) / f"{method}_{n}_{nz}_{precision}")
      options = jax.profiler.ProfileOptions()
      options.host_tracer_level = 3
      with jax.profiler.trace(path, profiler_options=options):
        jax.block_until_ready(compiled(field, medium))
    out = np.asarray(result[0]).astype(complex)
    finite = bool(np.all(np.isfinite(out)))
    memory = compiled.memory_analysis()
    row.update(
      status="ok" if finite else "nonfinite",
      dtype=str(result[0].dtype),
      median_seconds=float(np.median(durations)),
      min_seconds=float(np.min(durations)),
      max_seconds=float(np.max(durations)),
      relative_field_error=float(
        np.linalg.norm(out - exact) / np.linalg.norm(exact)
      )
      if finite
      else None,
      relative_intensity_error=float(
        np.linalg.norm(abs(out) ** 2 - abs(exact) ** 2)
        / np.linalg.norm(abs(exact) ** 2)
      )
      if finite
      else None,
      relative_power_error=float(
        abs(np.sum(abs(out) ** 2) / np.sum(abs(exact) ** 2) - 1)
      )
      if finite
      else None,
      reference_discrepancy=uncertainty,
      linear_rtol=tolerance,
      restart=restart,
      krylov_dim=krylov_dim,
      temp_bytes=None if memory is None else memory.temp_size_in_bytes,
      output_bytes=None if memory is None else memory.output_size_in_bytes,
    )
    return row


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sizes", type=int, nargs="+", default=[64, 128])
  parser.add_argument("--counts", type=int, nargs="+", default=[8, 32])
  parser.add_argument(
    "--methods", nargs="+", choices=METHODS, default=list(METHODS)
  )
  parser.add_argument(
    "--precisions", type=int, nargs="+", choices=[32, 64], default=[64, 32]
  )
  parser.add_argument("--repeats", type=int, default=5)
  parser.add_argument("--trace-dir")
  parser.add_argument("--output", default="/tmp/precision_investigation.json")
  args = parser.parse_args()
  rows = []
  report = dict(
    platform=platform.platform(),
    jax=jax.__version__,
    numpy=np.__version__,
    devices=[str(d) for d in jax.devices()],
    rows=rows,
  )
  for n in args.sizes:
    for method in args.methods:
      for nz in args.counts:
        for precision in args.precisions:
          row = measure(method, n, nz, precision, args.repeats, args.trace_dir)
          rows.append(row)
          print(
            method,
            n,
            nz,
            precision,
            row["status"],
            row.get("median_seconds"),
            row.get("relative_field_error"),
            flush=True,
          )
          Path(args.output).write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
          )


if __name__ == "__main__":
  main()
