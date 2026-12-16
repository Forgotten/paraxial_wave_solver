"""Validate investigation references and dtype claims; no speed thresholds."""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import eigh

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def load(name: str) -> ModuleType:
  spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


@pytest.mark.parametrize("method", ["etdrk4", "fd_rk4", "lanczos"])
def test_separable_reference_matches_full_2d(method: str) -> None:
  n = 6
  initial, (vx, vy), exact, _ = load(
    "performance_investigation"
  ).reference_problem(n, method)
  q = 2 * np.pi * np.fft.fftfreq(n, d=0.25)
  symbol = -q * q
  if method == "fd_rk4":
    t = q * 0.25
    symbol = (-2 * np.cos(2 * t) + 32 * np.cos(t) - 30) / (12 * 0.25**2)
  symbol = symbol[:, None] + symbol[None, :]
  if method == "lanczos":
    basis = np.eye(n * n).reshape(-1, n, n)
    lap = np.stack(
      [np.fft.ifft2(symbol * np.fft.fft2(v)).ravel() for v in basis], axis=1
    )
    index = np.broadcast_to(vx[:, None], (n, n))
    values, vectors = eigh(
      lap + np.diag(((2 * np.pi) ** 2 * (1 + index) ** 2).ravel())
    )
    expected = vectors @ (
      np.exp(0.8j * (np.sqrt(values + 0j) - 2 * np.pi))
      * (vectors.conj().T @ initial.ravel())
    )
  else:

    def rhs(z: float, flat: np.ndarray) -> np.ndarray:
      f = flat.reshape(n, n)
      index = vx[:, None] * np.cos(z) + vy[None, :] * np.cos(1.3 * z)
      return (
        1j * np.fft.ifft2(symbol * np.fft.fft2(f)) / (4 * np.pi)
        + 2j * np.pi * index * f
      ).ravel()

    ref = solve_ivp(
      rhs, (0, 0.8), initial.ravel(), method="DOP853", rtol=2e-13, atol=2e-14
    )
    assert ref.success, ref.message
    expected = ref.y[:, -1]
  assert exact.ravel() == pytest.approx(expected, rel=2e-11, abs=2e-11)


@pytest.mark.parametrize(
  "precision,dtype", [(32, "complex64"), (64, "complex128")]
)
def test_measure_checks_actual_dtype(precision: int, dtype: str) -> None:
  row = load("performance_investigation").measure(
    "etdrk4", 8, 32, precision, repeats=1
  )
  assert row["dtype"] == dtype
  assert row["status"] == "ok"
  assert row["relative_field_error"] < 1e-5
  assert row["relative_intensity_error"] < 1e-5
  assert row["median_seconds"] > 0


def test_pade_fp32_is_explicitly_unsupported() -> None:
  row = load("performance_investigation").measure("pade", 8, 8, 32)
  assert row["status"].startswith("unsupported")


def test_investigation_fourth_order_reference_is_resolved() -> None:
  benchmark = load("performance_investigation")
  rows = [
    benchmark.measure("etdrk4", 16, nz, 64, repeats=1) for nz in (4, 8, 16)
  ]
  errors = np.array([row["relative_field_error"] for row in rows])
  rates = np.log2(errors[:-1] / errors[1:])
  assert rates == pytest.approx(4, abs=0.3), errors
  assert errors.min() > 100 * max(row["reference_discrepancy"] for row in rows)
