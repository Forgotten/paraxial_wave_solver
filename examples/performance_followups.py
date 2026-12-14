"""Focused restart, basis-size, tolerance, history and adaptive-loop runs."""

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from performance_investigation import (
  measure,
  precision_context,
  reference_problem,
)

import paraxial_wave_solver as pws
from paraxial_wave_solver.src.adaptive import _trial


def adaptive_probe(n=128):
  """Compare the warm host controller with replay of the same accepted trials.

  Replay uses a known schedule and cannot choose steps; it only estimates the
  possible savings from moving control onto the device. It retains coarse and
  fine trials by returning their discrepancies, preventing dead-code removal.
  """
  with precision_context(True):
    initial, data, exact, _ = reference_problem(n, "etdrk4")
    sim = pws.SimulationConfig(n, n, 0.25, 0.25, 0.1, 8, 1.0)
    obj = pws.ParaxialWaveSolver(
      sim,
      pws.SolverConfig(method="spectral", stepper="etdrk4"),
      pws.PMLConfig(0, 0),
      lambda z, m: (
        m[0][:, None] * jnp.cos(z) + m[1][None, :] * jnp.cos(1.3 * z)
      ),
    )
    field, medium = jnp.asarray(initial), tuple(jnp.asarray(a) for a in data)
    cfg = pws.AdaptiveConfig(rtol=1e-6, atol=1e-8)

    def host():
      return obj.solve_adaptive(field, medium=medium, config=cfg)

    result = host()
    times = []
    for _ in range(5):
      start = time.perf_counter()
      result = host()
      result.field.block_until_ready()
      times.append(time.perf_counter() - start)
    hs = jnp.asarray(result.step_sizes)
    zs = jnp.concatenate((jnp.zeros(1), jnp.cumsum(hs)[:-1]))

    def replay(field, medium, zs, hs):
      def body(value, pair):
        coarse, fine = _trial(obj, value, pair[0], pair[1], medium, {})
        return fine, jnp.linalg.norm(fine - coarse)

      return jax.lax.scan(body, field, (zs, hs))

    compiled = jax.jit(replay).lower(field, medium, zs, hs).compile()
    jax.block_until_ready(compiled(field, medium, zs, hs))
    replay_times = []
    for _ in range(5):
      start = time.perf_counter()
      out = jax.block_until_ready(compiled(field, medium, zs, hs))
      replay_times.append(time.perf_counter() - start)
    np.testing.assert_allclose(out[0], result.field, rtol=1e-11, atol=1e-11)
    return dict(
      n=n,
      accepted=result.accepted,
      rejected=result.rejected,
      host_seconds=float(np.median(times)),
      replay_seconds=float(np.median(replay_times)),
      relative_error=float(
        np.linalg.norm(np.asarray(result.field) - exact)
        / np.linalg.norm(exact)
      ),
    )


def main():
  rows = []

  def record(label, **kwargs):
    row = measure(**kwargs)
    row["experiment"] = label
    rows.append(row)
    print(
      label,
      row["method"],
      row.get("restart"),
      row.get("krylov_dim"),
      row["status"],
      row.get("median_seconds"),
      row.get("relative_field_error"),
      flush=True,
    )
    Path("benchmarks/mac_followups.json").write_text(
      json.dumps(rows, indent=2) + "\n"
    )

  for method in ("crank_nicolson", "gauss4", "radau5"):
    for restart in (5, 8, 12, 20):
      record("restart", method=method, n=128, nz=8, precision=64,
             restart=restart)
    record("same_tolerance", method=method, n=128, nz=8, precision=64,
           linear_rtol=2e-5)
  for dimension in (8, 16, 32):
    record("krylov", method="lanczos", n=128, nz=8, precision=64,
           krylov_dim=dimension)
  for tolerance in (1e-6, 1e-8):
    record("tight_fp32", method="radau5", n=64, nz=8, precision=32,
           linear_rtol=tolerance)
  for history in (False, True):
    record(
      "history", method="etdrk4", n=256, nz=64, precision=32, history=history
    )
  adaptive = adaptive_probe()
  print(adaptive, flush=True)
  Path("benchmarks/mac_adaptive.json").write_text(
    json.dumps(adaptive, indent=2) + "\n"
  )


if __name__ == "__main__":
  main()
