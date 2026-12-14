"""Summarize CPU HLO operation durations, excluding nested control-flow spans.

These are sums of recorded operation durations, not exclusive wall-time shares.
Raw traces may include overlapping work. Profiling overhead affects tiny ops.
"""

import argparse
import collections
import gzip
import json
from pathlib import Path


def summarize(directory):
  rows = []
  for path in sorted(Path(directory).rglob("*.trace.json.gz")):
    data = json.loads(gzip.decompress(path.read_bytes()))
    totals, counts = collections.Counter(), collections.Counter()
    for event in data["traceEvents"]:
      if event.get("ph") != "X" or "hlo_op" not in event.get("args", {}):
        continue
      name = event["args"]["hlo_op"]
      if name.startswith(("while", "conditional", "call")):
        continue
      totals[name] += event.get("dur", 0.0)
      counts[name] += 1
    total = sum(totals.values())
    fft = sum(v for name, v in totals.items() if name.startswith("fft"))
    rows.append(
      dict(
        run=path.relative_to(directory).parts[0],
        summed_op_us=total,
        fft_us=fft,
        fft_fraction_of_summed_ops=fft / total if total else None,
        fft_calls=sum(
          v for name, v in counts.items() if name.startswith("fft")
        ),
        top_ops=[
          dict(name=name, microseconds=value, count=counts[name])
          for name, value in totals.most_common(12)
        ],
      )
    )
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory")
  parser.add_argument("--output", default="/tmp/cpu_trace_summary.json")
  args = parser.parse_args()
  rows = summarize(args.directory)
  Path(args.output).write_text(json.dumps(rows, indent=2) + "\n")
  for row in rows:
    print(
      row["run"],
      row["fft_calls"],
      row["fft_fraction_of_summed_ops"],
      row["top_ops"][:3],
    )


if __name__ == "__main__":
  main()
