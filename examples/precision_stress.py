"""Analytic checks for long Kerr/absorbing runs and optical root phases."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from performance_investigation import precision_context

import paraxial_wave_solver as pws
from paraxial_wave_solver.src.krylov import hermitian_function_action


def shifted_vacuum(initial, sim, rtol):
  """Experimental vacuum action; not wired into the production solver."""
  q = 2 * jnp.pi * jnp.fft.fftfreq(sim.nx, d=sim.dx)
  symbol = -(q[:, None] ** 2 + q[None, :] ** 2)

  def step(_, field):
    def laplacian(f):
      return jnp.fft.ifft2(symbol * jnp.fft.fft2(f))

    def action(mu):
      root = jnp.sqrt(sim.k**2 + mu + 0j)
      return jnp.exp(1j * sim.dz * mu / (root + sim.k))

    result = hermitian_function_action(
      laplacian, field, action, krylov_dim=16, rtol=rtol
    )
    return jnp.where(result.converged, result.solution, jnp.nan + 0j)

  return jax.jit(lambda f: jax.lax.fori_loop(0, sim.nz, step, f))(initial)


def run():
  rows = []
  for case in ("kerr_absorption", "optical_root"):
    methods = (
      ("split_step", "etdrk4", "rk4")
      if case == "kerr_absorption"
      else ("wide_angle", "lanczos", "shifted_lanczos")
    )
    for method in methods:
      for precision in (64, 32):
        with precision_context(precision == 64):
          n = 16
          dtype = np.complex64 if precision == 32 else np.complex128
          if case == "kerr_absorption":
            sim = pws.SimulationConfig(
              n, n, 1.0, 1.0, 0.01, 1000, 1.0, n2=0.03
            )
            index = 0.1 + 0.02j
            q = 2 * np.pi / n
            alpha = sim.k0 * index.imag
            nonlinear = (
              sim.k0 * sim.n2 * (-np.expm1(-2 * alpha * sim.lz)) / (2 * alpha)
            )
            factor = np.exp(
              -alpha * sim.lz
              + 1j
              * (
                sim.k0 * index.real * sim.lz
                + nonlinear
                - q * q * sim.lz / (2 * sim.k)
              )
            )

            def callback(z, m):
              return m

            sc = pws.SolverConfig(method="spectral", stepper=method)
          else:
            sim = pws.SimulationConfig(n, n, 1e-5, 1e-5, 0.001, 100, 632.8e-9)
            q = 2 * np.pi / (n * sim.dx)
            # Stable analytic carrier subtraction in float64.
            factor = np.exp(
              -1j * sim.lz * q * q / (np.sqrt(sim.k**2 - q * q) + sim.k)
            )
            index, callback = None, None
            sc = pws.SolverConfig(
              method="spectral",
              stepper="split_step" if method == "wide_angle" else "lanczos",
              propagator="wide_angle"
              if method == "wide_angle"
              else "helmholtz",
              krylov_dim=16,
              krylov_rtol=2e-5 if precision == 32 else 1e-9,
            )
          initial = np.broadcast_to(
            np.exp(2j * np.pi * np.arange(n)[:, None] / n), (n, n)
          )
          obj = pws.ParaxialWaveSolver(sim, sc, pws.PMLConfig(0, 0), callback)
          out, _ = obj.solve(
            jnp.asarray(initial.astype(dtype)),
            medium=index,
            return_history=False,
            checkpoint=False,
          )
          if method == "shifted_lanczos":
            out = shifted_vacuum(
              jnp.asarray(initial.astype(dtype)), sim, sc.krylov_rtol
            )
          out = np.asarray(out)
          exact = initial * factor
          finite = bool(np.all(np.isfinite(out)))
          row = dict(
            case=case,
            method=method,
            precision=precision,
            nz=sim.nz,
            finite=finite,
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
          )
          rows.append(row)
          print(row, flush=True)
  return rows


if __name__ == "__main__":
  Path("benchmarks/mac_precision_stress.json").write_text(
    json.dumps(run(), indent=2) + "\n"
  )
