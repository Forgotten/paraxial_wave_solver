# Accuracy versus cost

Run `python examples/solver_benchmarks.py --output /tmp/solver_benchmarks.json`.
The small default grid makes independent references affordable; increase the
transverse size through `run_case(n=...)` for scaling studies.

The suite separates four physical problems: smooth range-dependent paraxial
media, Kerr nonlinearity, absorption, and full-index near-cutoff propagation.
Paraxial references use tight-tolerance SciPy DOP853 on the same spectral grid;
the constant full-index reference uses a dense Hermitian eigendecomposition.
Different physical models are never ranked as substitutes for each other.

Each method refines dz at fixed grid and total range. The report selects the
fastest measured configuration **per method, problem, and grid size** meeting the requested
field-error target. Unreached targets and nonfinite results remain explicit.
This is temporal accuracy against the discretized equation, not continuum
spatial accuracy. The reference tolerance must remain smaller than errors of
interest; results at the reference/roundoff floor should not establish order.

Compilation is measured separately. Execution is warmed, synchronized, and
reported as a median. Compiler-reported temporary, argument, and output buffer
sizes are recorded separately; they are not process RSS or measured peak device
memory. Unsupported memory reports are null. FFT counts are static counts for
RK4, ETDRK4, and Strang; Magnus counts use the selected action plans evaluated
outside the timed region. Other iterative action counts are null,
not guesses. Timings exclude diagnostic instrumentation and reference solves.
Hardware, JAX version, and devices are saved with the report. Do not compare
unsynchronized timings or enforce speed thresholds in unit tests.

Tests verify reference conservation/decay, numerical convergence, metadata,
and accuracy selection. Runtime is deliberately not a pass/fail criterion.

### Larger grids

Run `python examples/solver_benchmarks.py --cases smooth absorption kerr
--sizes 128 256 512 --counts 16 --steppers etdrk4 --output /tmp/grid_cost.json`
(on one line). These cases are invariant in y: timing runs the full 2D solver,
while an independent 1D DOP853 reference exploits that invariant subspace.
Two reference tolerances must agree within 1e-10 relative error. This isolates
longitudinal error at a fixed spatial discretization; it is not a transverse
convergence study or a general 2D heterogeneity benchmark. Dense near-cutoff
references are restricted to grids no larger than 32 by the command-line tool.

### Acceleration and reference checks

`examples/implicit_tuning.py` sweeps residual tolerances and warm starts;
`examples/stage_preconditioning.py` compares the two Gauss/Radau references.
Both record field error against the checked DOP853 reference. Tightening dz
without tightening the linear solve can flatten or reverse the error trend,
particularly for Radau-5. Neither example selects a tolerance from timing alone.

Temporal tests for ETDRK4, adaptive propagation, Magnus-4, Lanczos, and
Gauss/Radau now require successful reference integrations at two tolerances.
The measured solver errors must exceed their reference discrepancy by a factor
of 100. Collocation tests cover both preconditioners and both initial guesses
with spectral, FD absorbing, and FD stretched spatial operators. These check
longitudinal integration of the semidiscrete equation; the existing spatial
operator tests address transverse discretization separately. Padé's rational
approximation error is tested separately from longitudinal refinement.

### Measured Fourier-state ETDRK4 comparison

On macOS-15.6-arm64-arm-64bit, JAX 0.11.1, cpu:0, a synchronized
seven-repeat median comparison of the physical-state kernel with the new
Fourier-state scan gave the following times. Both ran 16 steps of the smooth
benchmark with complex128, no history, and no checkpointing; execution order
alternated after compilation and warmup.

| Grid | Physical state (ms) | Fourier state (ms) | Runtime reduction |
|---|---:|---:|---:|
| 128² | 11.93 | 10.06 | 15.7% |
| 256² | 21.34 | 17.75 | 16.8% |
| 512² | 77.55 | 68.16 | 12.1% |

Relative field errors were approximately 4.55e-8 in both representations.
The static transform count fell from 160 to 130. These measurements describe
this CPU and problem, not an expected speedup on every backend or medium.

On the same CPU, the 128² absorption benchmark at 16 steps took about 189 ms
with the cached Gauss reference versus 234 ms with the mean-medium reference;
Radau took 350 ms versus 424 ms. Their field errors agreed (about 5.56e-8 and
6.63e-10, respectively). The additional block inversions outweighed savings
on this case, so the mean-medium preconditioner remains opt-in. Its exact
inverse property for spatially uniform, range-dependent media is separately
unit-tested with a single GMRES direction.
