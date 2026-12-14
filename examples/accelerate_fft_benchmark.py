"""Compare JAX, SciPy, and native Accelerate on a spectral multiplier chain.

Compile the small benchmark library (not a JAX extension):
clang -O3 -dynamiclib benchmarks/native/accelerate_fft.c \
  -framework Accelerate -o /tmp/paraxial_accelerate_fft.dylib
"""

import argparse
import ctypes
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from performance_investigation import precision_context
from scipy import fft


def benchmark(n, precision, library, steps=16, repeats=7):
  if n < 2 or n & (n - 1):
    raise ValueError(
      "The native experiment requires a power-of-two size >= 2."
    )
  dtype = np.complex64 if precision == 32 else np.complex128
  random = np.random.default_rng(4)
  field = (
    random.normal(size=(n, n)) + 1j * random.normal(size=(n, n))
  ).astype(dtype)
  multiplier = np.exp(-0.03j * random.random((n, n))).astype(dtype)
  lib = ctypes.CDLL(library)
  lib.make_plan.argtypes = [ctypes.c_int]
  lib.make_plan.restype = ctypes.c_void_p
  lib.free_plan.argtypes = [ctypes.c_void_p]
  native = getattr(lib, f"run{precision}")
  native.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int]
  native.restype = None
  plan = lib.make_plan(n.bit_length() - 1)
  if not plan:
    raise RuntimeError("Failed to create Accelerate plan.")
  output = np.empty_like(field)
  reference = np.fft.ifft2(
    np.fft.fft2(field.astype(complex)) * multiplier.astype(complex) ** steps
  )
  rows = []
  with precision_context(precision == 64):

    def jax_chain(value, multiplier):
      def body(_, f):
        return jnp.fft.ifft2(jnp.fft.fft2(f) * multiplier)
      return jax.lax.fori_loop(0, steps, body, value)

    f, m = jnp.asarray(field), jnp.asarray(multiplier)
    compiled = jax.jit(jax_chain).lower(f, m).compile()

    def native_run():
      native(plan, field.ctypes.data, multiplier.ctypes.data,
             output.ctypes.data, steps)
      return output

    def scipy_run(workers):
      value = field
      for _ in range(steps):
        value = fft.ifft2(
          fft.fft2(value, workers=workers) * multiplier, workers=workers
        )
      return value

    functions = {
      "jax": lambda: compiled(f, m).block_until_ready(),
      "accelerate": native_run,
      "scipy_1": lambda: scipy_run(1),
      "scipy_4": lambda: scipy_run(4),
    }
    durations = {name: [] for name in functions}
    for fn in functions.values():
      fn()
    try:
      for repeat in range(repeats):
        names = list(functions)
        if repeat % 2:
          names.reverse()
        for name in names:
          start = time.perf_counter()
          functions[name]()
          durations[name].append(time.perf_counter() - start)
      for name, fn in functions.items():
        out = np.asarray(fn())
        error = float(
          np.linalg.norm(out - reference) / np.linalg.norm(reference)
        )
        if error > (3e-5 if precision == 32 else 1e-11):
          raise AssertionError((name, n, precision, error))
        rows.append(
          dict(
            backend=name,
            n=n,
            precision=precision,
            steps=steps,
            median_seconds=float(np.median(durations[name])),
            relative_error=error,
          )
        )
    finally:
      lib.free_plan(plan)
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--library", default="/tmp/paraxial_accelerate_fft.dylib"
  )
  parser.add_argument("--output", default="/tmp/accelerate_fft.json")
  args = parser.parse_args()
  rows = []
  for n in (128, 256, 512):
    for precision in (64, 32):
      for row in benchmark(n, precision, args.library):
        rows.append(row)
        print(row, flush=True)
  with open(args.output, "w") as stream:
    json.dump(rows, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
  main()
