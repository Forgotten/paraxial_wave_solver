# Mac performance investigation

Measured 2026-11-15 on an **Apple M4, 10 CPU cores, 32 GiB RAM**, macOS 15.6
arm64. The project environment uses JAX 0.11.1 and SciPy 1.18.1. JAX exposes a
CPU device. MLX 0.32.4 was installed only in `/tmp/pwe-mlx-probe` for an isolated
Metal experiment; the project's dependencies and production solvers are unchanged.

The most useful next changes are **smaller GMRES restart storage**, **a numerically
stable shifted square-root action**, and an **optional MLX backend for large
FP32 spectral runs**. A blanket switch to FP32 or Accelerate is not supported
by these measurements.

![Measured CPU precision trade-offs and Metal timings](../benchmarks/mac_performance.png)

## Measurement and reference design

- The main sweep contains 96 configurations: twelve method/discretization
  choices, 64²/128² grids, 8/32 steps, and both precisions. The transverse grid
  spacing is 0.25 and total range is 0.8. Timings are five synchronized warm
  executions; construction, reference generation, transfers, and compilation
  are excluded. Compilation and compiler buffer sizes are recorded separately.
- Paraxial media vary in both x and y and in range. They are additively separable,
  so independent one-dimensional DOP853 integrations produce the exact product
  solution of the **semidiscrete** 2D problem. Two reference tolerances are checked.
  FD references use the independent fourth-order FD Fourier symbol, not the
  spectral symbol. These are temporal comparisons, not a claim that FD and
  spectral spatial errors are interchangeable.
- Full-index root problems have x-dependent medium and one y Fourier mode.
  An independent dense Hermitian eigendecomposition provides their reference,
  including the outgoing evanescent branch. They are not ranked against
  paraxial methods as though they solved the same equation.
- Tests compare the reduced references with full 2D integration or dense 2D
  eigendecomposition, verify actual output dtypes, and check fourth-order
  refinement above the reference uncertainty. Separate analytic stress tests
  cover absorption plus Kerr and optical carrier subtraction.
- CPU traces are collected **after** timing. Reported FFT percentages below are
  fractions of summed recorded HLO operation durations, excluding control-flow
  spans. They are not exclusive wall-time percentages: scheduling, overlapping
  work, and profiling overhead matter. A batched stage FFT is one recorded call.
- These smooth/separable cases do not represent every rough medium, stiff PML,
  nonlinear instability, near-cutoff spectrum, or inverse problem. Speed ratios
  vary between runs on this Mac; compare trends and matched accuracy,
  not the last timing digit. No speed thresholds are unit-test assertions.

Raw results and scripts are listed at the end of this report.

## Bottlenecks and acceleration options by method

| Method | Observed cost on 128², 8 steps, FP64 | Best next changes and constraints |
|---|---|---|
| Strang split-step | 16 FFT calls; about 62% of recorded operation time in FFTs. Potential phases are the other substantial work. | MLX for large FP32 grids; combine adjacent local half-flows when mathematically valid; cache stationary phases; use the homogeneous-medium exact propagator over the full requested interval. Preserve range sampling, nonlinear absorption formulas, and output planes. |
| Yoshida-4 | 48 FFT calls; about 71% in FFTs. Three Strang substeps per step. | Same FFT/backend improvements; compare fewer fourth-order steps against many second-order steps at matched error. Negative substeps and absorbers still restrict applicability. FP32 accumulated error can grow with refinement. |
| Spectral RK4 | 64 FFT calls; about 86% in FFTs. | FP32 or GPU FFTs; vectorize independent beams; retain the diffraction stability limit. ETDRK4 is attractive when that stability restriction forces extra steps, but is not automatically faster on an already stable problem. |
| FD RK4, order 4 | No FFTs. Repeated stencil/fused arithmetic and slice/halo operations dominate. It was slower than spectral RK4 on these grids. | Prototype fused, tiled stencils; reduce intermediate arrays and memory traffic; consider low-storage RK or native/Metal stencil kernels. Preserve the chosen discrete operator and its dispersion accuracy. |
| Spectral Crank–Nicolson | 312 FFT calls; about 40% in FFTs. GMRES basis copying, conjugation, and updates are major costs. | Reduce/tune restart storage; retain warm starts; match residual tolerance to final error; investigate stationary factorization or more effective preconditioning. FFT optimization alone misses much of the cost. |
| FD Crank–Nicolson, order 4 | 156 FFT calls from the Fourier preconditioner; about 19% in FFTs. GMRES storage and stencil work dominate. | Smaller restart; multigrid/domain-decomposition or sparse/ADI preconditioners for difficult FD problems; retain stretched/PML operators. An ADI replacement can change the integration scheme and needs separate accuracy tests. |
| ETDRK4 | 66 FFT calls; about 85% in FFTs. Fourier-state carry is already implemented. | GPU spectral backend; dtype policy; fuse pointwise stages and cache repeated medium samples. Preserve physical-space histories and gradients. Only use a homogeneous exact fast path when local physics actually permits it. |
| Magnus-4 | 640 FFT calls; about 59% in FFTs. Repeated Taylor actions and loop/control overhead dominate the remainder. | Match the action tolerance to requested field accuracy; tighter norm estimates, scalar trace shifting, and alternative exponential actions; a forward-only dynamic loop could avoid unused fixed-capacity iterations. Reverse-mode differentiation currently motivates fixed loop bounds. |
| Gauss-4 | 280 batched FFT calls; about 31% in FFTs. Coupled-stage GMRES basis traffic is dominant. | Smaller restart is immediately useful; consider stage transformations/Schur-based preconditioners and mixed-precision correction. The recently added mean-medium preconditioner is optional because its extra inversions can outweigh savings. |
| Radau-5 | 280 batched FFT calls; about 23% in FFTs. Three-stage vectors make basis traffic larger than Gauss. | Same as Gauss; tolerance selection is especially important to preserve fifth-order accuracy. Do not accept a low residual tolerance merely because intensity looks plausible. |
| Lanczos root action | 512 FFT calls; only about 13% in FFTs. Two large basis dot kernels alone account for about 202 ms of recorded work. | Shift away the optical carrier before forming the basis; preserve double precision for sensitive projected work; investigate active basis sizes, stopping at invariant-subspace breakdown, selective reorthogonalization, or rational Krylov. Simply shrinking the basis failed the current indicator. |
| Padé root propagator | Failed on the tested fine-grid root problems. Trace recorded 15,020 FFT calls and 1,000 inner GMRES iterations in the failing work. | First address conditioning and approximation validity: factored/partial-fraction shifted systems, better preconditioning, and rational approximation ranges. Replacing one high-degree denominator solve may help. Do not weaken residual checks to obtain a finite benchmark number; FP32 is currently explicitly unsupported. |
| Adaptive stepping | Host accept/reject loop, scalar synchronization, operator construction, and three full-step-equivalent trial evaluations. | A device-side controller or embedded estimator could help. Reusing accepted schedules is useful for repeated comparable runs, but schedule replay alone is not an adaptive algorithm. |

The source-level interpretation agrees with the traces: Lanczos uses two full
reorthogonalization passes; GMRES stores a restart-sized basis even when a solve
converges in fewer directions. Accelerating FFTs cannot remove those costs.

## Precision: what FP32 buys and what it loses

For these complex fields, “FP32” means **complex64** (two float32 components),
and “FP64” means **complex128**. Real grids, operator coefficients, and medium
arrays must follow the intended policy too. Casting only the initial field is
not enough if operator construction promotes it back to double precision.
[JAX dtype documentation](https://docs.jax.dev/en/latest/101/default_dtypes.html).

The following compares the same grid and eight steps. Implicit FP32 runs use
`linear_rtol=2e-5` versus `1e-11` in FP64; Magnus uses a 1e-6 versus 1e-12
Taylor budget. Thus their speedups combine **precision and tolerance changes**.
They are not pure arithmetic-throughput measurements.

| Method | FP64 ms | FP32 ms | Ratio | FP64 field error | FP32 field error |
|---|---:|---:|---:|---:|---:|
| split_step | 2.04 | 1.13 | 1.81× | 2.15e-04 | 2.15e-04 |
| yoshida4 | 5.77 | 2.97 | 1.94× | 2.90e-08 | 2.23e-06 |
| rk4 | 5.89 | 3.49 | 1.69× | 2.18e-07 | 2.49e-07 |
| fd_rk4 | 12.84 | 8.91 | 1.44× | 2.18e-07 | 2.63e-07 |
| etdrk4 | 6.68 | 3.61 | 1.85× | 2.17e-07 | 3.06e-07 |
| crank_nicolson | 78.72 | 24.45 | 3.22× | 1.09e-04 | 1.09e-04 |
| fd_cn | 76.42 | 25.02 | 3.05× | 1.09e-04 | 1.09e-04 |
| magnus4 | 77.59 | 33.68 | 2.30× | 1.63e-08 | 3.07e-07 |
| gauss4 | 200.41 | 60.87 | 3.29× | 1.17e-07 | 3.62e-07 |
| radau5 | 267.40 | 72.54 | 3.69× | 3.04e-09 | 2.55e-06 |
| lanczos | 426.03 | 198.16 | 2.15× | 2.05e-13 | 9.88e-07 |

At matched `linear_rtol=2e-5`, FP64 itself became faster: CN took 43.8 ms,
Gauss 61.4 ms, and Radau 139.3 ms. Compare those with the FP32 numbers before
attributing the entire speedup to narrower arithmetic. These are separate
warm runs, so small differences are not statistically established gains.

**Quality findings:**

- On the short smooth problem, RK4/ETDRK4 retained field errors around 2–5e-7
  in FP32. Their much smaller FP64 errors at 32 steps were lost to roundoff.
- Yoshida FP32 error increased from 2.23e-6 at 8 steps to 8.13e-6 at 32 steps
  on 128², while FP64 improved from 2.90e-8 to 1.13e-10. More steps are not
  always more accurate in lower precision.
- Radau at `linear_rtol=1e-6` gave about 2.98e-7 field error on the 64² test;
  demanding `1e-8` in FP32 returned nonfinite output. A tolerance below useful
  arithmetic resolution can waste work and trigger the existing residual guard.
- After 1,000 steps with analytic Kerr plus absorption, FP32 errors were about
  3.02e-5 (Strang), 6.82e-6 (ETDRK4), and 8.14e-7 (RK4). This is one plane-wave
  stress test, not a general ranking of nonlinear solvers.
- In the 632.8 nm optical root test, production Lanczos FP32 had **3.13e-2 field
  error but only 5.20e-6 intensity error**. Its convergence indicator did not
  detect the loss caused by forming/subtracting large carrier quantities.
  Intensity or power alone is therefore an inadequate acceptance metric.
  (Since resolved: the production kernel now uses the shifted operator below
  and reaches 1.5e-6 field error on this test. The figures above and the traces
  in this report predate that change.)

A promising numerical reformulation is to apply Krylov to

\[
B=H-k^2I=L_\perp+k_0^2\delta n(2n_0+\delta n),
\qquad
\sqrt{k^2+\mu}-k=\frac{\mu}{\sqrt{k^2+\mu}+k}.
\]

The numerator is formed directly, avoiding subtraction of two numbers near
k². A **vacuum-only experimental implementation** in `precision_stress.py`
reduced that optical FP32 field error to **2.21e-6** (FP64: 5.20e-15).
This is a strong next implementation candidate, not a validated replacement
for heterogeneous or near-cutoff propagation. Near the branch point, intrinsic
conditioning and evanescent-branch accuracy still need careful tests.

Recommended policy:

1. Offer FP32 as an explicit accuracy/performance option, not a global default
   change. Validate complex field error, intensity, power, and requested
   observables against a converged FP64 run on the user's medium and range.
2. For short, smooth, moderate-accuracy runs, FP32 is promising. For approximately
   1e-8 accuracy, long coherent-phase propagation, ill-conditioned solves,
   near-cutoff roots, or sensitive inverse problems, retain FP64 until tested.
3. Prototype **mixed precision**: FP32 fields/FFTs with FP64 phase/coefficient
   preparation, reductions, projected eigensystems, or residual correction.
   These are proposals; no mixed-precision production speedup is claimed here.
   CPU/GPU transfers can eliminate the benefit if high-precision corrections
   require moving full fields between backends.
4. When enabling FP32 in the current API, set the JAX precision mode **before**
   constructing the solver and medium, create complex64/float32 arrays, and
   inspect the returned dtype. The experiment uses a scoped precision context;
   application code should normally use a consistent process-wide policy.

The finest FP64 Radau errors in this sweep approach the reference discrepancy;
their exact digits should not be used to certify fifth order. The separate
convergence suite uses an explicit uncertainty-separation check. Likewise, the
FP32 Radau error at the looser 2e-5 linear tolerance is mostly a solve-tolerance
effect: the FP64 run with that same tolerance also had about 2.53e-6 error.

## Lower-risk speedups already measured

### GMRES storage

At the same FP64 `linear_rtol=1e-11`, 128², eight steps:

| Method | Restart 20 | Best tested smaller restart | Time | Reduction |
|---|---:|---:|---:|---:|
| CN | 75.4 ms | 5 | 54.5 ms | 28% |
| Gauss-4 | 148.9 ms | 8 | 96.8 ms | 35% |
| Radau-5 | 278.1 ms | 5 | 133.3 ms | 52% |

Field errors stayed essentially unchanged. A smaller restart can require more
cycles on difficult media, so expose profiles/autotuning rather than replacing
the default blindly. Tests must continue to verify both unpreconditioned
residuals and adjoint gradients. `linear_restart` is already configurable.

Lanczos dimensions 8 and 16 were faster but failed the convergence indicator;
32 passed. Those are rejected optimizations, not speedups at matched accuracy.

### Adaptive control and saved output

A warm ETDRK4 adaptive run accepted four steps with no rejection: host control
took 22.24 ms; replaying the same coarse/fine trials in a device scan took
20.52 ms. That is only about 8% overhead reduction on this case, **not** evidence
for a dramatic controller speedup. Small grids or many rejected steps may differ.
A device controller also needs output buffering and explicit differentiation
semantics.

For 256² complex64, 64 ETDRK4 steps, saving every field grew compiler-reported
output storage from 0.50 MiB to 32.50 MiB. Runtime rose from 79.5 to 82.4 ms.
Use `return_history=False`, larger `save_every`, or reduced observables when
full fields are unnecessary. This storage measurement is not process peak RSS.
Checkpointing primarily concerns reverse-mode memory; disabling it in these
forward-only measurements does not establish the best setting for gradients.

## Native Accelerate: where it is already used, and where it helps

This environment's NumPy reports Accelerate BLAS/LAPACK. More importantly,
initializing JAX's LAPACK extension imports SciPy's Cython LAPACK module, whose
installed binary links to Accelerate. Consequently, changing a NumPy BLAS
setting is not a new acceleration route for these JAX eigendecompositions.
This matches the [JAX LAPACK registration source](https://raw.githubusercontent.com/jax-ml/jax/main/jaxlib/cpu/lapack.cc).
It does not mean every XLA matrix product uses Accelerate; the large basis dots
need their own kernel-level analysis.

FFT dispatch is separate from BLAS. The current
[OpenXLA CPU FFT implementation](https://raw.githubusercontent.com/openxla/xla/main/xla/backends/cpu/runtime/fft_thunk.cc)
uses DUCC; linking NumPy to Accelerate does not redirect JAX FFTs to vDSP.
Apple provides [complex 2D FFTs through vDSP](https://developer.apple.com/documentation/accelerate/vdsp).
A production JAX binding would need an explicit integration such as
[JAX FFI](https://docs.jax.dev/en/latest/ffi.html), with derivative rules,
batching/layout semantics, plan lifetime management, and thread safety.
A Python callback inside each propagation step is not an adequate substitute.

I compiled and ran a small native C experiment linked with `-framework Accelerate`.
It caches FFT plans, keeps scratch arrays, includes interleaved/split layout
conversion and normalization, and runs sixteen FFT–multiplier–inverse-FFT pairs.
JAX and native C both loop internally; SciPy loops in Python with one or four
FFT workers. Seven warm repeats alternate backend order. Every output is
checked against a direct float64 Fourier reference.

| Grid | JAX FP32 | vDSP FP32 | JAX FP64 | vDSP FP64 |
|---|---:|---:|---:|---:|
| 128² | 1.15 ms | 0.88 ms | 2.35 ms | 13.43 ms |
| 256² | 4.42 ms | 4.56 ms | 5.54 ms | 96.56 ms |
| 512² | 13.30 ms | 23.48 ms | 17.67 ms | 494.36 ms |

An explicit-temporary-buffer vDSP variant did not change the overall conclusion:
it helped at some small FP32 sizes but remained poor in FP64 and slower at
512². These numbers concern the tested legacy vDSP 2D APIs and layout strategy,
not every possible Accelerate FFT implementation. A row/column or newer API
implementation would need its own measurements. SciPy's four-worker FFTs were
competitive at some sizes but did not consistently beat JAX.

**Recommendation:** do not replace the JAX CPU FFT backend wholesale with this
vDSP prototype. A narrowly targeted FP32 FFI experiment could still be useful,
but it is lower priority than the measured GMRES and GPU opportunities.
The native prototype owns mutable scratch and is deliberately single-caller;
it is not safe as a shared concurrent production plan.

## Apple GPU: JAX Metal versus MLX

Apple currently lists float64, complex64, and complex128 as unsupported by
[jax-metal](https://developer.apple.com/metal/jax/). Installing that plugin would
therefore not make the current complex-valued solver a supported drop-in GPU
application. Splitting complex fields into real/imaginary channels would be a
substantial backend change, especially for FFTs and implicit differentiation.

MLX provides [2D FFTs](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.fft.fft2.html).
The isolated MLX probe successfully used this M4's Metal GPU for a compiled,
complex64, 32-step linear Strang solver, with resident inputs and synchronized
output. Its loop is unrolled by the prototype; this is a backend-plus-execution
strategy comparison, not a claim about raw GPU throughput alone.

| Grid | Current JAX CPU | MLX Metal prototype | Ratio | CPU field error | GPU field error |
|---|---:|---:|---:|---:|---:|
| 128² | 3.96 ms | 3.88 ms | 1.02× | 1.37e-5 | 1.59e-5 |
| 256² | 14.02 ms | 4.25 ms | 3.30× | 1.42e-5 | 1.49e-5 |
| 512² | 44.24 ms | 14.27 ms | 3.10× | 1.39e-5 | 1.75e-5 |

The first MLX case took 6.84 seconds including first compilation/evaluation;
subsequent size cases took 0.04–0.06 seconds. Those cold costs are excluded from
warm timings and matter for one-off runs.

This prototype covers a linear, real-index Strang case only. It does not port
ETDRK4, Kerr/absorption handling, adaptive control, implicit solves, observables,
checkpointing, or the JAX autodiff API. Those are acceptance requirements for
an optional backend. Prefer keeping the whole propagation on one backend;
frequent JAX/MLX handoffs could erase the speedup. Large batched ensembles are
another promising GPU workload, but were not benchmarked here.

## Implementation order and acceptance criteria

1. **GMRES restart profiles/autotuning:** use 5/8/12/20 candidates, retain the
   residual guard, and select at matched field error. Validate heterogeneous
   index, absorption/stretching, and gradient accuracy. Avoid repeated tuning
   during propagation.
2. **Shifted root formulation:** implement B directly and rationalize the
   carrier-removed multiplier; test optical wavelengths, mixed propagating and
   evanescent spectra, range variation, branch-point sensitivity, and projected
   precision. Preserve the existing model and convergence indicators.
3. **Explicit precision policy:** validate FP32 and selected mixed-precision
   paths against reference tolerances and long-range phase tests. Do not silently
   reinterpret an unattainable requested tolerance.
4. **Optional MLX spectral backend:** start with full Strang parity, then ETDRK4;
   benchmark 128²–1024² and ensembles at matched accuracy. Keep JAX as the
   reference/differentiable backend until gradients and feature parity are tested.
5. **Lanczos/GMRES basis kernels:** reduce full-basis traffic, consider compiled
   dimension buckets and active-size logic, and measure native BLAS/custom
   kernels before adopting them. Revalidate orthogonality and branch accuracy.
6. **Magnus action planning and device adaptive control:** reduce operator calls
   and avoid unnecessary synchronization while preserving requested error and
   differentiability semantics.
7. **FD and Padé specialization:** fused stencils, sparse/multigrid
   preconditioners, and factored rational actions. Treat Padé robustness as a
   prerequisite to meaningful speed comparisons.

For repeated workloads, retain solver instances/JIT signatures, pass changing
media as arrays, and consider a persistent compilation cache. These reduce
setup/compilation costs, not the measured warm kernel time. The
[JAX cache documentation](https://docs.jax.dev/en/latest/persistent_compilation_cache.html)
describes the supported mechanism. Thread-pool settings and outer ensemble
parallelism should be measured together to avoid oversubscription.

A separate process with `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false` gave
mixed results at 128²: FP32 spectral RK4 and ETDRK4 improved modestly in that
run, whereas Lanczos became about 1.7× slower. This flag controls only part of
the CPU execution path; it does not mean the entire process is single-threaded.
There is no evidence here for a universal thread-setting override.

## Reproduction and artifacts

All commands run from the repository root with its Python environment:

```bash
.conda/bin/python examples/performance_investigation.py \
  --sizes 64 128 --counts 8 32 --output benchmarks/mac_precision.json
.conda/bin/python examples/performance_investigation.py \
  --sizes 128 --counts 8 --precisions 64 --repeats 1 \
  --trace-dir /tmp/pwe_mac_traces --output benchmarks/mac_trace_runs.json
.conda/bin/python examples/summarize_cpu_traces.py /tmp/pwe_mac_traces \
  --output benchmarks/mac_cpu_trace_summary.json
.conda/bin/python examples/performance_followups.py
.conda/bin/python examples/precision_stress.py
clang -O3 -dynamiclib benchmarks/native/accelerate_fft.c \
  -framework Accelerate -o /tmp/paraxial_accelerate_fft.dylib
.conda/bin/python examples/accelerate_fft_benchmark.py \
  --output benchmarks/mac_fft_backends.json
# Add -DUSE_SCRATCH at compilation and use --library to repeat the second variant.
# Optional MLX, kept separate from the project environment:
.conda/bin/python -m pip install --target /tmp/pwe-mlx-probe mlx==0.32.4
PYTHONPATH=/tmp/pwe-mlx-probe:. .conda/bin/python examples/mlx_probe.py
```

Numerical results are checked into `benchmarks/mac_*.json`; raw traces remain
in `/tmp/pwe_mac_traces` and are summarized in the checked-in JSON. Profiling
follows [JAX's synchronized tracing guidance](https://docs.jax.dev/en/latest/profiling.html).
Optional native and Metal probes are experiments, not installed dependencies
or production backends. No solver defaults were changed by this investigation.

Validation completed: **390 tests passed**, with the existing expected warning
that an outer absorber reduces Yoshida's overall order. Ruff and `git diff
--check` passed. Native FFT comparisons enforce reference-error thresholds;
the MLX prototype checks its final field against the independent reference.
The optical FP32 production-root failure is deliberately reported rather than
hidden by an intensity-only test.
