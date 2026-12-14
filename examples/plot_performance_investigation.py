"""Plot the saved Mac investigation results (no new timing runs)."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
  rows = json.loads((ROOT / "benchmarks/mac_precision.json").read_text())[
    "rows"
  ]
  methods = [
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
  ]
  selected = {
    (r["method"], r["precision"]): r
    for r in rows
    if r["n"] == 128 and r["nz"] == 8
  }
  fig, axes = plt.subplots(1, 3, figsize=(15, 6), layout="constrained")
  y = np.arange(len(methods))
  ratios = [
    selected[m, 64]["median_seconds"] / selected[m, 32]["median_seconds"]
    for m in methods
  ]
  axes[0].barh(y, ratios, color="#246b9e")
  axes[0].set_yticks(y, methods)
  axes[0].invert_yaxis()
  axes[0].axvline(1, color="gray", linestyle="--")
  axes[0].set_xlabel("FP64 time / FP32 time")
  axes[0].set_title("CPU: dtype + tolerance policy\n128², 8 steps")
  for precision, marker, color in [(64, "o", "#246b9e"), (32, "x", "#d77722")]:
    errors = [selected[m, precision]["relative_field_error"] for m in methods]
    axes[1].scatter(
      errors, y, label=f"FP{precision}", marker=marker, color=color
    )
  axes[1].set_yticks(y, methods)
  axes[1].invert_yaxis()
  axes[1].set_xscale("log")
  axes[1].set_xlabel("Relative complex-field error")
  axes[1].set_title("Precision has an accuracy cost\nIndependent references")
  axes[1].legend()
  cpu = json.loads(
    (ROOT / "benchmarks/mac_mlx_cpu_baseline.json").read_text()
  )["rows"]
  gpu = json.loads((ROOT / "benchmarks/mac_mlx.json").read_text())["rows"]
  for data, label, color in [
    (cpu, "JAX CPU", "#246b9e"),
    (gpu, "MLX Metal prototype", "#d77722"),
  ]:
    axes[2].plot(
      [r["n"] for r in data],
      [1000 * r["median_seconds"] for r in data],
      "o-",
      label=label,
      color=color,
    )
  axes[2].set_xlabel("Grid width (square grids)")
  axes[2].set_ylabel("Warm runtime (ms)")
  axes[2].set_title("FP32 Strang, 32 steps\nField errors ≈ 1.4–1.8 × 10⁻⁵")
  axes[2].legend()
  for ax in axes:
    ax.grid(axis="x", alpha=0.2)
  fig.suptitle(
    "Apple M4: measured opportunities and accuracy trade-offs", fontsize=16
  )
  fig.savefig(ROOT / "benchmarks/mac_performance.png", dpi=160)
  plt.close(fig)


if __name__ == "__main__":
  main()
