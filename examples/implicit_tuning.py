"""Compare implicit solve tolerances and warm starts against checked references.

Run from the project root: python examples/implicit_tuning.py --n 128.
A linear residual tolerance is not a bound on the final propagation error.
"""

import argparse
import json

from solver_benchmarks import run_case


def study(n=32, counts=(8, 16, 32)):
  """Return timings and field errors; retain failures as explicit rows."""
  return [row for warm in (False, True) for tolerance in (1e-6, 1e-9, 1e-12)
          for row in run_case('absorption', counts=counts, n=n,
                              steppers=('crank_nicolson', 'gauss4', 'radau5'),
                              linear_rtol=tolerance, linear_warm_start=warm)]


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--n', type=int, default=32)
  parser.add_argument('--counts', type=int, nargs='+', default=[8, 16, 32])
  parser.add_argument('--output', default='/tmp/implicit_tuning.json')
  args = parser.parse_args()
  rows = study(args.n, tuple(args.counts))
  with open(args.output, 'w') as stream:
    json.dump(rows, stream, indent=2, allow_nan=False)
  for row in rows:
    print(row['stepper'], row['nz'], row['linear_warm_start'],
          row['linear_rtol'], row['relative_error'], row['median_seconds'])


if __name__ == '__main__':
  main()
