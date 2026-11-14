"""Measure stage preconditioning on the same checked absorption reference."""

import argparse
import json

from solver_benchmarks import run_case


def study(n=32, counts=(8, 16, 32)):
  """Compare cached diffraction and stage-dependent mean-medium inverses."""
  return [row for reference in ('diffraction', 'mean_medium')
          for row in run_case('absorption', counts=counts, n=n,
                              steppers=('gauss4', 'radau5'),
                              stage_preconditioner=reference)]


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--n', type=int, default=32)
  parser.add_argument('--counts', type=int, nargs='+', default=[8, 16, 32])
  parser.add_argument('--output', default='/tmp/stage_preconditioning.json')
  args = parser.parse_args()
  rows = study(args.n, tuple(args.counts))
  with open(args.output, 'w') as stream:
    json.dump(rows, stream, indent=2, allow_nan=False)
  for row in rows:
    print(row['stepper'], row['nz'], row['stage_preconditioner'],
          row['relative_error'], row['median_seconds'])


if __name__ == '__main__':
  main()
