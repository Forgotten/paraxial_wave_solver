"""Optional isolated Metal experiment, not an alternative production backend.

Install MLX in a separate environment or temporary target. Run with that target
on PYTHONPATH. Tests FFT chains and a linear Strang solver against independent
references. No production JAX differentiation or API compatibility is implied.
"""

import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from performance_investigation import reference_problem


def run(n, steps=32):
  initial, media, reference, uncertainty = reference_problem(n, "split_step")
  h, k, dx = 0.8 / steps, 2 * np.pi, 0.25
  q = 2 * np.pi * np.fft.fftfreq(n, d=dx)
  multiplier = np.exp(
    -1j * h * (q[:, None] ** 2 + q[None, :] ** 2) / (2 * k)
  ).astype(np.complex64)
  field = mx.array(initial.astype(np.complex64))
  vx, vy = (mx.array(a.astype(np.float32)) for a in media)
  diffraction = mx.array(multiplier)

  @mx.compile
  def propagate(f, vx, vy, diffraction):
    for step in range(steps):
      z = (step + 0.5) * h
      index = vx[:, None] * np.cos(z) + vy[None, :] * np.cos(1.3 * z)
      phase = mx.exp(1j * (k * h / 2) * index)
      f = phase * mx.fft.ifft2(mx.fft.fft2(phase * f) * diffraction)
    return f

  mx.eval(field, vx, vy, diffraction)
  start = time.perf_counter()
  mx.eval(propagate(field, vx, vy, diffraction))
  compile_and_first = time.perf_counter() - start
  times = []
  for _ in range(7):
    start = time.perf_counter()
    out = propagate(field, vx, vy, diffraction)
    mx.eval(out)
    times.append(time.perf_counter() - start)
  out = np.array(out)
  error = float(np.linalg.norm(out - reference) / np.linalg.norm(reference))
  if error > 3e-5:
    raise AssertionError((n, error))
  return dict(
    n=n,
    nz=steps,
    precision=32,
    method="split_step",
    median_seconds=float(np.median(times)),
    relative_field_error=error,
    compile_and_first_seconds=compile_and_first,
    reference_discrepancy=uncertainty,
  )


def main():
  available = mx.metal.is_available()
  print("Metal available:", available, flush=True)
  if not available:
    raise RuntimeError("Metal is not accessible in this process.")
  mx.set_default_device(mx.gpu)
  report = dict(
    mlx=mx.__version__, device_info=mx.metal.device_info(), rows=[]
  )
  for n in (128, 256, 512):
    row = run(n)
    print(row, flush=True)
    report["rows"].append(row)
    Path("benchmarks/mac_mlx.json").write_text(
      json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
  main()
