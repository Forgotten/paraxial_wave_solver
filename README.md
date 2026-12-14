# Paraxial Wave Solver

[![CI](https://github.com/Forgotten/paraxial_wave_solver/actions/workflows/ci.yml/badge.svg)](https://github.com/Forgotten/paraxial_wave_solver/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Forgotten/paraxial_wave_solver/blob/main/examples/demo.ipynb)

A JAX-based numerical solver for the paraxial wave equation in 3D, with examples
for optical beam propagation in vacuum and in inhomogeneous media such as
atmospheric or underwater turbulence.

## Documentation

- [Sampled media and range interfaces](docs/sampled_media.md)

- [Gauss-4 and Radau-5](docs/collocation_integrators.md)

- [Accuracy-versus-cost benchmarks](docs/benchmarks.md)
- [Mac bottlenecks, precision, Accelerate, and Metal investigation](docs/mac_performance_investigation.md)

- [Hermitian square-root actions](docs/square_root_actions.md)
- [Magnus-4 propagation](docs/magnus_integrators.md)
- [Adaptive propagation](docs/adaptive_stepping.md)
- [ETDRK4: fourth-order exponential propagation](docs/exponential_integrators.md)

- [Solver capabilities and selection](#choosing-a-solver)
- [Implicit solvers: runnable examples, accuracy, diagnostics, and gradients](docs/implicit_solvers.md)
- [New functionality and numerical corrections](#new-functionality-and-numerical-corrections)
- [API reference](#api-reference) and [examples](#examples)

## Features

- **Modular design.** Simulation, solver and PML settings are frozen dataclasses,
  validated on construction.
- **Fast.** The propagation loop is a JIT-compiled `jax.lax.scan`, and every
  z-independent operator is built once rather than per step.
- **Multiple solvers.** Split-step Fourier, RK4, ETDRK4, Magnus-4, and
  Crank–Nicolson, with spectral and supported finite-difference discretizations
  at orders 2/4/6, plus a second-order isotropic 9-point stencil.
- **Experimental full-index propagation.** Rotated Padé and Hermitian Lanczos
  actions place the heterogeneous index inside the one-way Helmholtz square root.
- **Implicit linear algebra.** Matrix-free GMRES with FFT preconditioning,
  explicit residual checks, and implicit differentiation.
- **Absorbing boundaries.** Perfectly matched layers, as an absorbing potential
  or via complex coordinate stretching.
- **Analytical beams.** Gaussian, Laguerre-Gaussian and Hermite-Gaussian modes,
  branchless in `z`, so they can be `jit`-ed and `vmap`-ed over propagation
  distance.
- **Beyond the linear paraxial problem.** Optional Kerr nonlinearity, complex
  refractive index for absorption and gain, a wide-angle propagator, 4th-order
  splitting and 2/3 spectral filtering — all opt-in, with defaults unchanged.
- **Diagnostics.** Power, centroid, D4-sigma widths, M², Strehl, mode overlap,
  scintillation and encircled power — computable inside the propagation loop.
- **Monte-Carlo ensembles.** `ensemble_solve` propagates many realizations of a
  random medium at once, vectorized within chunks so that peak memory is set by
  the chunk rather than by the ensemble, with ensemble statistics and bootstrap
  error bars alongside.
- **Differentiable.** `jax.grad` runs through `solve` end to end, with
  grouped checkpointing to reduce reverse-mode memory; the saving depends on
  the available divisors of `nz` and the history stride.
- **Typed and linted.** Type hints throughout; `ruff` clean.

## Installation

```bash
git clone https://github.com/Forgotten/paraxial_wave_solver.git
cd paraxial_wave_solver
pip install -e .
```

The examples assume an editable install. For the test and lint tooling:

```bash
pip install -e ".[dev]"
```

## Quick start

```python
import paraxial_wave_solver as pws

sim_config = pws.SimulationConfig(
    nx=256, ny=256, dx=0.5, dy=0.5, dz=1.0, nz=100, wavelength=1.0
)
solver_config = pws.SolverConfig(method='spectral', stepper='split_step')
pml_config = pws.PMLConfig(width_x=20, width_y=20, strength=2.0)

# Vacuum: omit delta_n_fn entirely.
solver = pws.ParaxialWaveSolver(sim_config, solver_config, pml_config)

psi_0 = pws.gaussian_beam(sim_config, w0=10.0)
psi_final, psi_history = solver.solve(psi_0)
```

`psi_final` is the envelope at `z_0 + nz * dz`. `psi_history[j]` is the envelope
at `z_0 + j * save_every * dz`, so index `0` is `psi_0` itself.

## The equation being solved

Every method in this package integrates the same quantity: the slowly varying
**envelope** $\psi$, not the physical field. This section states exactly what
$\psi$ is and exactly what equation it obeys, because both conventions below
are frequently misapplied and neither can be inferred from the API.

### Derivation

Start from the scalar Helmholtz equation for a monochromatic field $E$, with
$k_0 = 2\pi/\lambda$ the vacuum wavenumber and $n(x,y,z)$ the refractive index:

```math
\nabla^2 E + k_0^2\, n^2(x,y,z)\, E = 0
```

Factor out the fast carrier along the propagation axis,

```math
E(x,y,z) = \psi(x,y,z)\, e^{i k z}, \qquad k = k_0 n_0
```

Substituting and cancelling the carrier gives an equation that is **still
exact**:

```math
\frac{\partial^2 \psi}{\partial z^2}
  + 2 i k \frac{\partial \psi}{\partial z}
  + \nabla_\perp^2 \psi
  + k_0^2 \left( n^2 - n_0^2 \right) \psi = 0
```

Two approximations give the default paraxial equation. The square-root
models described below use different diffraction generators.

**1. The paraxial (slowly varying envelope) approximation** drops the second
$z$-derivative, on the grounds that the envelope changes little over a
wavelength:

```math
\left| \frac{\partial^2 \psi}{\partial z^2} \right|
  \ll \left| 2 k \frac{\partial \psi}{\partial z} \right|
```

This is the step that makes the problem an initial-value problem in $z$: one
first-order equation marching forward, rather than a boundary-value problem.
It also discards the backward-propagating wave, so there are no reflections
from index structure.

**2. Weak index contrast.** Writing $n = n_0 + \delta n$ with
$\delta n \ll n_0$,

```math
n^2 - n_0^2 = 2 n_0\, \delta n + \delta n^2 \;\approx\; 2 n_0\, \delta n
```

What remains, solved for the $z$-derivative, is the default paraxial equation:

```math
\boxed{\;\frac{\partial \psi}{\partial z}
  = \frac{i}{2 k_0 n_0} \nabla_\perp^2 \psi
  + i k_0\, \delta n\, \psi \;}
```

### The paraxial equation, with Kerr and absorption

```math
\frac{\partial \psi}{\partial z}
  = \underbrace{\frac{i}{2 k_0 n_0} \mathcal{L}_\perp \psi}_{\text{diffraction}}
  + \underbrace{i k_0 \left( \delta n(x,y,z) + n_2 \lvert \psi \rvert^2 \right) \psi}_{\text{refraction and Kerr}}
  - \underbrace{\sigma(x,y)\, \psi}_{\text{PML}}
```

| Term | Meaning | Controlled by |
|---|---|---|
| $\frac{i}{2 k_0 n_0} \mathcal{L}_\perp \psi$ | Diffraction | `method`, `fd_order`, `propagator` |
| $i k_0\thinspace \delta n\thinspace \psi$ | Refraction; complex $\delta n$ gives absorption or gain | `delta_n_fn` |
| $i k_0 n_2 \lvert \psi \rvert^2 \psi$ | Kerr self-phase modulation | `n2` |
| $-\sigma\thinspace \psi$ | PML absorption, non-physical, zero in the interior | `PMLConfig` |

$\mathcal{L}_\perp$ is the transverse Laplacian
$\partial^2/\partial x^2 + \partial^2/\partial y^2$, discretized by the chosen
`method`. Under complex coordinate stretching it becomes

```math
\mathcal{L}_\perp
  = \frac{1}{s_x} \frac{\partial}{\partial x}
    \left( \frac{1}{s_x} \frac{\partial}{\partial x} \right)
  + \frac{1}{s_y} \frac{\partial}{\partial y}
    \left( \frac{1}{s_y} \frac{\partial}{\partial y} \right),
  \qquad s = 1 + i\sigma
```

which is where the absorption lives in that mode, and why $\sigma$ is then not
also applied as a potential.

With no PML and real $\delta n$, the equation is norm-conserving: the total
power $\sum \lvert \psi \rvert^2$ is invariant. That is what
`test_energy_conservation_vacuum` checks.

### Wide-angle: the approximation that is not made

For a homogeneous medium, `propagator='wide_angle'` skips approximation 1. Rather than dropping the
second $z$-derivative, it factors Helmholtz into forward- and
backward-travelling parts and keeps the forward one:

```math
\frac{\partial \psi}{\partial z}
  = i \left( \sqrt{k^2 + \nabla_\perp^2} - k \right) \psi
```

The square root of an operator is awkward in general, which is why the
literature reaches for Padé approximants. In Fourier space it is diagonal, so
no approximation is needed:

```math
\widehat{D}_{\text{paraxial}}(h) = \exp\left( -\frac{i h k_\perp^2}{2k} \right),
  \qquad
  \widehat{D}_{\text{wide}}(h) = \exp\left( i h \left( \sqrt{k^2 - k_\perp^2} - k \right) \right)
```

Expanding the root for $k_\perp \ll k$ gives $-k_\perp^2 / 2k$, so the paraxial
operator is the leading term of the wide-angle one. Past the light line
($k_\perp \gt k$) the root turns imaginary and the multiplier decays, which is
the correct treatment of evanescent components.

With a heterogeneous medium, this option still splits the homogeneous root
from the local `i*k0*delta_n` term; it does not put the index inside the root.
The experimental `pade` method below implements that different model.

### What the steppers do with it

**`split_step`** alternates the two halves of the equation, each solved exactly
in its own domain — diffraction as a multiplier in Fourier space, everything
else pointwise in real space. One Strang step is

```math
\psi(z + \Delta z) = \mathcal{N}\!\left( \tfrac{\Delta z}{2} \right)
  \, \mathcal{D}(\Delta z) \,
  \mathcal{N}\!\left( \tfrac{\Delta z}{2} \right) \psi(z)
```

where $\mathcal{D}$ applies $\widehat{D}$ above and

```math
\mathcal{N}(h) = \exp\left[ i k_0 \left( \delta n + n_2 \lvert \psi \rvert^2 \right) h \right]
```

For real index the expression above is exact. With complex index and Kerr,
the implementation integrates the changing intensity in the nonlinear phase.
The PML is applied as $e^{-\sigma \Delta z / 2}$ at each end of the full
step. `splitting_order=4` composes three such steps with Yoshida weights
$w_1 = \left( 2 - 2^{1/3} \right)^{-1}$ and $w_0 = 1 - 2 w_1$, the middle one
running backwards.

**`rk4`** applies the classic four-stage Runge–Kutta scheme directly to the
right-hand side above, with $\mathcal{L}_\perp$ a finite-difference stencil or
the spectral Laplacian.

### Two conventions

**The solver propagates an envelope, not the field.** $E = \psi e^{ikz}$ with
$k = 2\pi n_0/\lambda$. Analytical beams return the full field by default; pass
`envelope_only=True` when comparing them against solver output.

**Refractive index is supplied as a perturbation.** `delta_n_fn(z, medium)`
must return $\delta n = n - n_0$, so **vacuum is zero, not one**. Omit
`delta_n_fn` entirely and the solver treats the domain as vacuum and drops the
refraction term altogether. Returning $1$ for vacuum injects a spurious
$e^{i k_0 L_z}$, which remains undetected whenever $k_0 L_z$ is a multiple of
$2\pi$, as it is for `wavelength=1.0` with an integer propagation distance.

## Choosing a solver

Choose the physical model and boundary treatment first, then the stepper:

| Stepper / propagator | Spatial methods | Index and nonlinearity | Boundary support | Accuracy and limits |
|---|---|---|---|---|
| `split_step` / `paraxial` | Spectral | Real/complex index; Kerr | Absorbing potential | Strang order 2; optional Yoshida order 4 for smooth media without the outer PML split |
| `split_step` / `wide_angle` | Spectral | Local real/complex index; Kerr | Absorbing potential | Homogeneous exact root plus local refraction; order 2 only |
| `etdrk4` / `paraxial` | Spectral | Real/complex index; Kerr | Absorbing potential | Order 4 for smooth problems; local terms remain explicit |
| `rk4` / `paraxial` | Spectral or FD | Real/complex index; Kerr | Absorbing potential; FD stretching | Order 4 in z for smooth problems; conditional stability |
| `crank_nicolson` / `paraxial` | Spectral or FD | Real/complex index; `n2=0` | Absorbing potential; FD stretching | Order 2 in z; iterative solves and phase accuracy limit useful steps |
| `gauss4`, `radau5` / `paraxial` | Spectral or FD | Real/complex index; `n2=0` | Absorbing potential; FD stretching | Orders 4 and 5; coupled residual-checked stage solves |
| `magnus4` / `paraxial` | Spectral or FD | Real/complex index; `n2=0` | Absorbing potential | Order 4 for smooth range variation; bounded scaled exponential actions |
| `lanczos` / `helmholtz` | Spectral or FD | Real index; `n2=0` | Periodic, no absorber | Krylov dimension refinement plus order-2 midpoint sampling; forward use only |
| `pade` / `helmholtz` | Spectral or FD | Real index; `n2=0` | Periodic, no absorber | Experimental full-index root; float64 required; rational and midpoint errors must be checked separately |

FD supports orders 2/4/6 and the second-order isotropic nine-point stencil.
The nine-point stencil requires square cells and does not support stretching.
All methods use periodic transverse grids underneath any absorber. There are
no selectable Dirichlet or Neumann boundaries. The default stepper in
`SolverConfig` remains `rk4`; select split-step explicitly when desired.

The following historical benchmark covers the explicit methods only; it does
not compare their runtime with the new implicit methods.

Measured on a 256×256 grid, `dz=0.005`, `nz=200`, float32, against the analytical
Gaussian in vacuum:

| `method` | `stepper` | Relative L2 error | Time | Notes |
|---|---|---|---|---|
| `spectral` | `split_step` | 1.7e-05 | **35 ms** | 2nd order in z; unitary vacuum diffraction |
| `spectral` | `rk4` | **5.9e-07** | 150 ms | 4th order in z, but z-step limited |
| `finite_difference` | `rk4`, `fd_order=2` | 2.0e-04 | 198 ms | |
| `finite_difference` | `rk4`, `fd_order=4` | 1.9e-06 | 750 ms | |
| `finite_difference` | `rk4`, `fd_order=6` | 1.9e-06 | 2000 ms | |
| `finite_difference` | `rk4`, `compact=True` | 2.6e-04 | 535 ms | 2nd order, more isotropic |

**`spectral` with `split_step` is the recommended default.** It is roughly four
times faster than the next explicit alternative in this benchmark. Its
homogeneous diffraction substep has no explicit stability restriction, but
medium variation, nonlinearity, and splitting error still constrain accuracy.
Use `rk4` where the additional order in `z` outweighs the increased runtime,
and `finite_difference` where a local operator is required, for example to
employ complex coordinate stretching in the PML, which the spectral method
does not admit.

Two combinations are rejected at construction rather than silently substituted:
`split_step` requires `method='spectral'`, and `compact=True` requires
`method='finite_difference'` with `dx == dy`.

### Step-size stability

The paraxial diffraction operator is purely imaginary, so **RK4 is stable only
while `|lambda| * dz` stays within about 2.83**, where `lambda` is the largest
eigenvalue of the discrete Laplacian divided by `2 * k0 * n0`. Exceeding it causes
the solution to diverge. The solver checks this on construction and warns with the
maximum stable `dz`:

```
RuntimeWarning: RK4 step size is above the stability limit: |lambda| * dz = 4.24
exceeds 2.83. The propagation will diverge. Reduce dz below 0.0333, coarsen the
transverse grid, or use method='spectral' with stepper='split_step', which has no
step size restriction.
```

The limit tightens as the grid is refined — it scales as `dx**2` — so a run that
is stable at one resolution may not be at twice the resolution.
`split_step` has no such diffraction stability restriction. The RK4 warning
checks background diffraction only; index, Kerr, and absorbing terms can
introduce additional restrictions.

## Optional numerical schemes

### Fourth-order exponential integration

`SolverConfig(method='spectral', stepper='etdrk4')` integrates homogeneous
paraxial diffraction exactly and uses four explicit stages for refraction,
Kerr, and absorption. It supports the shared history, observable, checkpoint,
and gradient interfaces. Local terms still impose stability limits; smooth
range dependence is needed for fourth-order convergence. See the
[ETDRK4 guide](docs/exponential_integrators.md) for a runnable example,
endpoint-sampling conventions, and restrictions.

Every option below defaults to off, so existing code is unaffected.

### Nonlinear media

Set `n2` on the simulation config to add an intensity-dependent index
`n2 * |psi|**2`, turning the propagation into a nonlinear Schroedinger
equation. RK4, split-step, and ETDRK4 implement it; the split-step form is a pure phase, so
it conserves power up to roundoff for real index without PML or filtering.

```python
sim_config = pws.SimulationConfig(..., n2=0.02)
```

Above the critical power the nonlinear lens overcomes diffraction and the beam
self-focuses. `examples/kerr_self_focusing.py` sweeps through that threshold.

### Absorption and gain

`delta_n_fn` may return complex values. A positive imaginary part absorbs, at
the rate `exp(-2 * k0 * Im(delta_n) * z)` in power; a negative one amplifies.

```python
solver = pws.ParaxialWaveSolver(
    sim_config, solver_config, pml_config,
    lambda z, medium: 0.01j,      # uniform absorption
)
```

### Higher-order splitting

`splitting_order=4` uses a Yoshida composition of three Strang sub-steps, the
middle one running backwards. It costs three times as much per step and
therefore becomes advantageous once the step size is small enough to lie in the
asymptotic regime, beyond which it is substantially more accurate at equal
cost. Measured through a strongly refracting medium over `lz=20`:

| steps | Strang (order 2) | Yoshida (order 4) |
|---|---|---|
| 160 | 3.0e-02 | 1.5e-02 |
| 320 | 7.1e-03 | 2.0e-03 |
| 640 | 1.8e-03 | 1.5e-04 |
| 1280 | 4.4e-04 | 1.2e-05 |

The PML attenuation is applied once per full step rather than inside each
sub-step: a backwards sub-step through a damping term would amplify instead of
absorb. This outer absorber split reduces the overall order to two, and the
solver warns when it is combined with `splitting_order=4`. Without PML, fourth
order still requires a sufficiently smooth medium. Wide-angle plus fourth-order
splitting is rejected because its negative substep amplifies evanescent modes.

### Wide-angle propagation

`propagator='wide_angle'` replaces the small-angle operator with the exact
square root, `exp(1j * dz * (sqrt(k**2 - k_perp**2) - k))`. In Fourier space
this is a diagonal multiplier, so the exact root costs the same as the paraxial
form and no Pade approximation is needed. Components beyond the light line get
an imaginary root and decay, which is the correct treatment of evanescent
waves rather than mis-propagating them.

The two agree to `O(theta**4)`, where `theta` is the divergence angle, so the
difference only matters for tightly focused beams:

| `w0` | `theta` | difference |
|---|---|---|
| 0.6 | 0.53 | 1.2e-01 |
| 0.8 | 0.40 | 3.1e-02 |
| 1.2 | 0.27 | 5.3e-03 |
| 1.6 | 0.20 | 1.6e-03 |

### Dealiasing

`dealias=True` applies the 2/3 rule, zeroing the upper third of each transverse
wavenumber axis. A cubic nonlinearity spreads energy to three times its input
wavenumber, and anything past Nyquist folds back onto the grid as spurious
low-frequency structure. The mask folds into the precomputed propagator, so it
adds no transform per step. It is a filter, not exact cubic dealiasing; the
final nonlinear half-step can repopulate the discarded band. Check grid
refinement and power loss when enabling it.

### Implicit paraxial and full-index square-root propagation

See the [complete implicit-solver guide](docs/implicit_solvers.md) for a runnable
example, compatibility matrix, error-control workflow, and lower-level APIs.

`stepper='crank_nicolson'` integrates the linear paraxial equation with a
midpoint-frozen index, using `(I - h*A/2) psi_next = (I + h*A/2) psi`.
It supports spectral and FD2/4/6 or nine-point discretizations, complex index,
and the existing absorbing boundaries. It requires `n2=0`. For a skew-Hermitian
periodic generator it preserves norm up to iterative-solve error; larger steps
still incur phase error. It is not L-stable for very stiff absorption.

```python
pws.enable_x64()  # Use double precision for a tight iterative tolerance.
solver_config = pws.SolverConfig(
    method='finite_difference', fd_order=4, stepper='crank_nicolson',
    linear_rtol=1e-8,
)
```

The experimental `stepper='pade', propagator='helmholtz'` approximates the
**whole one-way propagator**, with the full index inside the operator:

```math
H(z) = \mathcal L_\perp + k_0^2(n_0+\delta n(z))^2, \qquad
\partial_z\psi = i(\sqrt{H(z)}-k_0n_0)\psi.
```

The outgoing branch has positive imaginary square root on negative real
eigenvalues, giving evanescent decay. This remains a forward-only model;
range variation is frozen at each midpoint and does not model backscatter.
It is different from the homogeneous-root/local-refraction split above, and
from the fractional Laplacian `sqrt(-Delta)`.

```python
pws.enable_x64()  # Before creating arrays or constructing the solver.
solver_config = pws.SolverConfig(
    method='spectral', stepper='pade', propagator='helmholtz',
    pade_order=4, linear_rtol=1e-10,
)
pml_config = pws.PMLConfig(0, 0, 0.0)
```

This initial implementation requires real index, `n2=0`, float64, and periodic
boundaries without PML. FD discretizations are also supported. Rotated Padé
coefficients approximate `exp(i*h*k*(sqrt(H/k**2)-1))`; operator polynomials
are applied without forming a dense matrix, with an FFT reference
preconditioner and GMRES denominator solve. This is a prototype: degree,
rotation, spectral range, and step size determine accuracy and stability.
There is no universal guarantee near cutoff or far into the evanescent band.
Polynomial evaluation can also become ill-conditioned on broad spectra; a
small linear residual does not establish rational approximation accuracy.
Large `k*dz` can overflow the series or underflow its exponential prefactor;
invalid or fully underflowed coefficients produce NaNs. Refining dz alone does
not remove the finite-degree root approximation error.
Use degree refinement and `src.rational.pade_multiplier` to inspect the scalar
response; for small problems compare with a dense eigendecomposition.

Both implicit kernels return NaNs on failed residual checks. Padé also returns
NaNs for a complex medium supplied through a traced callback. For diagnostics,
`src.linear_solvers.solve_linear_system` returns the candidate, relative
residual, and convergence flag. Gradients are implicit: the derivative solves
have their own tolerance and convergence check, and return NaNs on failure.
Tighten tolerances and check directional derivatives for an inverse problem.

Run `python examples/implicit_propagation.py` for independent dense-reference
checks and a convergence figure.

## New functionality and numerical corrections

The current additions retain the configuration dataclasses and shared `solve`
interface. Existing default methods are unchanged.

| Addition or correction | Behavior and how to use it |
|---|---|
| Hermitian square-root actions | Use `stepper='lanczos', propagator='helmholtz'` or standalone `square_root_action` with a refinement indicator |
| Magnus-4 | Set `stepper='magnus4'` for fourth-order linear paraxial propagation in smooth range-dependent media |
| Adaptive stepping | Use `solve_adaptive` for local error control, exact output planes, and accepted/rejected step counts |
| ETDRK4 | Set `stepper='etdrk4'` for fourth-order spectral paraxial propagation with explicit local physics |
| Crank–Nicolson | Set `stepper='crank_nicolson'`; supports the linear paraxial equation with spectral or FD operators |
| Full-index square-root propagation | Select `stepper='pade', propagator='helmholtz'`; enable float64 and disable PML and Kerr |
| Shared iterative solver | `src.linear_solvers.solve_linear_system` returns a candidate, relative residual, and convergence flag |
| Rational function utilities | `src.rational.pade_coefficients`, `polynomial_action`, and `pade_multiplier` construct, apply, and inspect the approximation |
| Physical parameter overrides | `build_operators` now carries `k0`, `n0`, and `dz` through kernels and callback coordinates, including nonzero media |
| Stable homogeneous root | Wide-angle diffraction uses `-q**2/(sqrt(k**2-q**2)+k)` to avoid cancellation in float32 |
| Kerr with complex index | The frozen-index local flow integrates the changing intensity in the Kerr phase for absorption and gain |
| Compatibility guards | Wide-angle with Yoshida order 4 is rejected; an outer PML with Yoshida warns that overall order is 2 |
| Order-zero absorber | The constant-depth profile remains zero in the interior |
| Corrected examples | Intensity plots use squared amplitude; the tilted paraxial reference uses `qx/k` drift; turbulence diagnostics use a reference at the same plane and include the final plane |

| Input checks | Non-finite configuration values, complex `n2`, mismatched field shapes, unresolved float32 coordinates or knots, and random media the grid cannot represent raise `ValueError` |
| Implicit solves | The iteration stops on the true residual; previously it could stop early and reject a step that would have converged |
| Implicit gradients | Independent of objective scaling, with a transposed preconditioner; failed solves give NaNs rather than zeros |

The convergence examples and regression tests cover these additions. Nonperiodic
discretizations and rational Krylov/AAA actions remain planned extensions.

## Usage

### Inhomogeneous media

Pass the medium to `solve` rather than closing over it. The medium then travels
as a traced argument, so one compiled solver serves any number of realizations
instead of recompiling for each:

```python
import jax
import jax.numpy as jnp

delta_n = pws.random_medium(
    sim_config, correlation_length=2.0, strength=0.01,
    key=jax.random.PRNGKey(0),
)

def delta_n_fn(z, medium):
    # floor, not round: the split-step samples at sub-step midpoints, and
    # round-half-to-even on i + 0.5 would visit half the slices twice and
    # the other half never.
    index = jnp.clip(jnp.floor(z / sim_config.dz).astype(int),
                     0, sim_config.nz - 1)
    return medium[:, :, index]

solver = pws.ParaxialWaveSolver(
    sim_config, solver_config, pml_config, delta_n_fn
)
psi_final, _ = solver.solve(psi_0, medium=delta_n, return_history=False)
```

`medium` is an arbitrary pytree, so it can carry more than one array — a volume
together with the absolute `z` at which it starts, for example, which is how
`examples/turbulence_propagation.py` chains chunks through a single solver.

Two volume generators are provided: `random_medium` for a Gaussian correlation
function, and `random_medium_spectral` for a Von Karman turbulence spectrum
parameterised by `Cn2`, and the outer and inner scales `L0` and `l0`.

### Streaming phase screens

A volume costs `nx * ny * nz` — 105 MB at 256×256×400, a gigabyte at
production sizes — and exists only so `delta_n_fn` can index it. `phase_screen`
generates one transverse screen at a time instead, so the medium becomes a
PRNG key:

```python
def delta_n_fn(z, medium):
    step = jnp.floor(z / sim_config.dz).astype(int)
    return pws.phase_screen(
        jax.random.fold_in(medium, step), sim_config,
        correlation_length=1e-3, strength=4.4e-7,
    )

solver.solve(psi_0, medium=jax.random.PRNGKey(0))
```

`fold_in` yields a reproducible screen per step without splitting `nz` keys in
advance, and it is traceable, so the step index may itself be a tracer.

This reproduces a slice of `random_medium` in the transverse plane — same
variance, same correlation length — because integrating the 3D spectrum over
`kz` leaves the same functional form. **It does not reproduce correlation along
z.** `random_medium` filters isotropically in three dimensions, so its
consecutive slices are correlated; independent screens are the thin-screen
limit. Measured lag-one correlation:

| | volume | screens |
|---|---|---|
| transverse | 0.985 | 0.985 |
| longitudinal | 0.985 | **−0.003** |

Independent screens can approximate media whose longitudinal correlation
length is much shorter than the chosen screen spacing; generate a correlated
volume when that assumption does not apply. `strength` here is the index
standard deviation per screen, not an integrated phase variance. Refining `dz`
at fixed screen strength changes the random model; this API does not implement
a Brownian phase increment with amplitude proportional to `sqrt(dz)`.

### Turbulence ensembles

A single propagation through a random medium is one realization and carries no
statistical meaning in isolation: the speckle pattern it produces is a property
of that particular draw of the medium. The quantities of physical interest are
moments over the ensemble, and `ensemble_solve` estimates them by propagating
many realizations together:

```python
keys = jax.random.split(jax.random.PRNGKey(0), 512)
fields, _ = pws.ensemble_solve(solver, psi_0, keys, chunk_size=64)
statistics = pws.ensemble_statistics(fields, sim_config)
```

`fields` has shape `(n_realizations, nx, ny)`. `chunk_size` is a memory control
rather than a physical parameter: the driver applies `vmap` within a chunk and
`lax.map` across chunks, so peak scratch memory is set by the chunk. Measured
as compiled temporary memory on a 64×64 grid at `chunk_size=2`:

| realizations | chunked | plain `vmap` |
|---|---|---|
| 4 | 232 kB | 297 kB |
| 8 | 232 kB | 559 kB |
| 16 | 232 kB | 1083 kB |
| 32 | **232 kB** | **2132 kB** |

The chunked driver is flat in the ensemble size where a plain `vmap` grows
linearly with it, which is what makes ensembles of a realistic size feasible.

`ensemble_statistics` returns the long-exposure intensity, the pointwise and
on-axis scintillation indices, beam wander, the coherence radius, and both the
long- and short-exposure widths. The two widths quantify the central effect of
an ensemble average: wander displaces the instantaneous pattern between
realizations, which the average records as a broadening.

#### How many realizations are required

`ensemble_standard_error` bootstraps the realization axis, which is the only
reliable way to answer this, because the answer depends strongly on the
statistic. Measured relative standard error at 512 realizations:

| statistic | weak | moderate |
|---|---|---|
| beam wander | 3.0% | 3.1% |
| on-axis $\sigma_I^2$ | 6.5% | 12.9% |

Both converge as the inverse square root of the ensemble size, but with
different prefactors: the scintillation index is a ratio of fourth to second
intensity moments and inherits the heavy tail of a near-exponential intensity
distribution. Since the error falls as $N^{-1/2}$, closing that factor of two
to four costs four to sixteen times as many realizations. The scintillation index
is additionally biased low at small ensemble size, so a short run reports a
value that is wrong rather than one that is visibly noisy.

#### Spatial resolution is a precondition

Scintillation statistics are meaningless when the speckle they describe is not
resolved by the transverse grid. The relevant diagnostic is the measured
coherence radius in units of `dx`; below roughly three cells the scintillation
index cannot be trusted. Measured at a fixed physical domain with 4096
realizations per row, for index strengths of 3e-6 (saturated) and 1.1e-6
(moderate), with bootstrap standard errors:

| strength | `nx` | `dx` | coherence radius / `dx` | $\sigma_I^2$ |
|---|---|---|---|---|
| 3e-6 | 128 | 0.200 mm | 1.41 | 3.40 ± 0.63 |
| 3e-6 | 192 | 0.133 mm | 2.24 | 3.42 ± 0.37 |
| 3e-6 | 256 | 0.100 mm | 3.00 | 2.67 ± 0.19 |
| 1.1e-6 | 128 | 0.200 mm | 3.61 | 0.241 ± 0.013 |
| 1.1e-6 | 192 | 0.133 mm | 5.66 | 0.243 ± 0.034 |
| 1.1e-6 | 256 | 0.100 mm | 7.21 | 0.220 ± 0.011 |

The moderate case shows no dependence on resolution within its errors. In the
saturated case even 4096 realizations leave errors of 7 to 18%, so these data
neither establish convergence nor measure the discretization error. Check both
the coherence radius against `dx` and the standard error before reporting a
scintillation index; `examples/turbulence_ensemble.py` prints both.

### Controlling memory

A full history is `(nz, nx, ny)` complex values, which reaches gigabytes for long
runs — 839 MB for a 512×512 grid with `nz=400`. Store fewer planes, or none:

```python
psi_final, history = solver.solve(psi_0, save_every=10)   # nz // 10 planes
psi_final, _ = solver.solve(psi_0, return_history=False)  # nothing allocated
```

`save_every` must divide `nz`. It reduces what is allocated rather than
allocating everything and slicing. Omitting the history entirely is also the
fastest path, approximately 1.4 times faster than retaining it in full.

### Absorbing boundaries

`PMLConfig(width_x, width_y, strength)` sets the layer depth in grid points and
the peak absorption. The strength requires tuning: too weak and the boundary
transmits, too strong and the layer itself reflects. Interior residual for a beam driven
into the boundary, against a reference domain twice as wide:

| `strength` | 0.0 | 0.5 | 2.0 | **4.0** | 8.0 |
|---|---|---|---|---|---|
| residual | 0.49 | 0.28 | 0.094 | **0.011** | 0.093 |

Set `use_complex_stretching=True` to absorb inside the differential operator
instead of through a damping potential. This applies to the finite difference
solvers only; the spectral method falls back to the absorbing potential.

### Diagnostics

`paraxial_wave_solver.src.diagnostics` provides the standard beam measures, all
pure functions of a field. Moments follow the ISO 11146 definitions: widths are
D4-sigma, and `m_squared` uses the full space-frequency covariance including the
position–wavenumber cross term, so it is a propagation invariant rather than
growing away from the waist.

| Function | Returns |
|---|---|
| `total_power`, `peak_intensity` | Scalars |
| `centroid`, `beam_width`, `m_squared` | `(x, y)` pairs |
| `second_moments` | `(sigma_xx, sigma_yy, sigma_xy)` |
| `rms_radius`, `scintillation_index` | Scalars |
| `strehl_ratio`, `overlap` | Comparison against a reference field |
| `encircled_power` | Power fraction inside a radius |
| `ensemble_scintillation_index` | Pointwise index across a stack of runs |
| `long_exposure_intensity` | Ensemble-averaged intensity |
| `beam_wander` | Spread of the centroid across realizations |
| `mutual_coherence`, `coherence_radius` | Field correlation about the peak |
| `beam_diagnostics` | The common ones, as a dict |
| `ensemble_statistics` | The ensemble ones, as a dict |

Pass any of them to `solve` as `observable_fn` and they are evaluated inside the
loop, so the history holds numbers rather than fields:

```python
def observable(psi, z):
    return pws.beam_diagnostics(psi, sim_config)

psi_final, history = solver.solve(psi_0, observable_fn=observable)
history['m2_x']        # shape (nz // save_every,)
```

`examples/turbulence_diagnostics.py` tracks beam quality through four
turbulence strengths this way, recording 10 kB of metrics in place of 105 MB of
fields.

Two caveats apply. `strehl_ratio` is a ratio of peak values and may therefore
exceed unity for a speckled field in which a random hot spot exceeds the
unaberrated peak; `overlap` is the more robust measure of the fraction of a
mode that survives. The spatial `scintillation_index` is dominated by the dark
background unless the beam fills the grid, so a `mask` selecting the
illuminated region should be supplied.

### Differentiation

`solve` is a pure JAX function, so `jax.grad`, `jax.jvp` and `jax.vmap` work
through it directly — including through the in-loop diagnostics, which makes
any of them usable as an objective:

```python
def objective(phase):
    psi, _ = solver.solve(psi_0 * jnp.exp(1j * phase), return_history=False)
    return -pws.encircled_power(psi, sim_config, radius=1.0)

gradient = jax.grad(objective)(phase)
```

The following applies to fixed-step differentiable methods, including Magnus-4.
The host adaptive controller and derivatives through Lanczos breakdown or repeated
Ritz eigenvalues are not supported; use Padé for differentiable full-index work.

What carries a gradient:

| quantity | how |
|---|---|
| `psi_0` | directly |
| `medium`, and anything inside it | directly — it is an arbitrary pytree |
| parameters closed over by `delta_n_fn` | directly |
| `n0`, `k0`, `dz` | through `solver.build_operators({'n0': ...})`, passed to `solve(operators=...)` |

The diffraction operators are built once when the solver is constructed, from
concrete configuration values. To differentiate with respect to one of those
constants, rebuild the operators from a traced value. An overridden `dz` also
changes callback coordinates and the final propagation plane; index callbacks
must index their data using its physical sampling coordinates:


```python
def objective(n0):
    operators = solver.build_operators({'n0': n0})
    psi, _ = solver.solve(psi_0, operators=operators, return_history=False)
    return beam_spread(psi)
```

Constructing an entirely new solver inside the traced function is also valid
and yields the same gradient; `build_operators` is less expensive, since it
reuses the PML profile and omits revalidation at every evaluation.

Two conventions apply. JAX returns the **conjugate** cotangent for a real loss
of a complex input, so the directional derivative pairs as `Re(grad * delta)`.
For the paraxial split-step method with real index, no absorber, and no
filtering, total power is insensitive to the index up to roundoff. A vanishing
power gradient is then expected. This statement does not extend to evanescent
losses in a square-root model or to arbitrary numerical schemes. Differentiate instead a quantity on which the medium acts, such as the
beam radius or the encircled power.

### Checkpointing

Reverse mode must retain sufficient state to replay the propagation backwards,
a requirement that is linear in `nz` in the absence of mitigation. `solve` groups steps into
blocks of `sqrt(nz)` and rematerializes each group, so the cost grows as
`sqrt(nz)` when suitable group sizes are available. Groups must divide `nz`
and be multiples of `save_every`; for prime `nz` with `save_every=1`, the
current chooser falls back to one step per group and does not achieve the
square-root memory scaling. Stored histories and gradient outputs add their
own memory costs. Measured on a Kerr run at 64×64, as compiled temporary
memory for one reverse pass:

| `nz` | `checkpoint=False` | `checkpoint=True` | |
|---|---|---|---|
| 100 | 23.0 MB | 2.7 MB | 8.5× |
| 400 | 91.8 MB | 5.3 MB | 17.2× |
| 1600 | 367.1 MB | 10.6 MB | **34.7×** |

The saving grows with `nz`, which is the signature of `sqrt(n)` against `n`:
over that 16× range the unchecked run grows 15.9× and the checkpointed one
3.9×, against the 4.0× that `sqrt` predicts. It costs one additional forward
pass per group during a backward pass and nothing when no gradient is taken,
and is therefore enabled by default. Pass `checkpoint=False` to benchmark
against it.

Per-step rematerialization, the more immediate choice, also reduces the
requirement, by a constant factor of approximately seven, but the scan still
stores the state entering every step, so the growth remains linear. The
grouping is what changes the scaling.

### Buffer donation

`solve(..., donate_psi_0=True)` lets XLA reuse the input buffer for the output.
It is disabled by default because **it destroys `psi_0`**: after the call the
array is deleted and reading it raises. This is consequential in practice,
since the input beam is generally also required for plotting or as the
reference in an `overlap`.

The saving is one field, approximately 2 MB on a 512×512 complex64 grid. It is
not a route to reclaiming the medium: XLA can reuse an input buffer only when
some output has the same shape and dtype, and `solve` returns a field, so an
`(nx, ny, nz)` volume has no counterpart. Donation of such an array is refused
with a warning and has no effect.

For memory reduction, `checkpoint` and `phase_screen` should be preferred; both
save orders of magnitude more.

### Precision

JAX defaults to float32, which limits the achievable accuracy. Switch before
creating any arrays:

```python
pws.enable_x64()
```

For the Laguerre-Gaussian benchmark at 632.8 nm this takes the error from 2.2e-05
to 3.5e-13.

Float32 also limits the propagation coordinate. It separates steps of `dz` only
up to about `1e6 * dz` from the origin. Beyond that a range-dependent medium
would be sampled at repeated planes, so `solve` and `solve_adaptive` raise
`ValueError`; under a traced `z_0` or `dz`, `solve` returns NaNs. Use float64, or
measure range from a nearer origin. Media that ignore `z` are unaffected.

## API reference

### `SimulationConfig`

| Field | Meaning |
|---|---|
| `nx`, `ny` | Transverse grid points |
| `dx`, `dy` | Transverse grid spacing |
| `dz`, `nz` | Propagation step size and number of steps |
| `wavelength` | Vacuum wavelength |
| `n0` | Background refractive index (default `1.0`) |
| `n2` | Real Kerr coefficient (default `0.0`, the linear problem) |

Derived properties: `k0` (vacuum wavenumber), `k` (`2*pi*n0/wavelength`), and
`lx`, `ly`, `lz` (domain extents).

### `SolverConfig`

| Field | Values | Meaning |
|---|---|---|
| `method` | `'spectral'`, `'finite_difference'` | Spatial discretization |
| `stepper` | `'rk4'`, `'split_step'`, `'crank_nicolson'`, `'pade'`, `'etdrk4'`, `'magnus4'`, `'lanczos'`, `'gauss4'`, `'radau5'` | z-propagation scheme |
| `fd_order` | `2`, `4`, `6` | Finite difference accuracy |
| `compact` | `bool` | Isotropic 9-point stencil; requires `dx == dy` |
| `splitting_order` | `2`, `4` | Strang, or a Yoshida composition |
| `propagator` | `'paraxial'`, `'wide_angle'`, `'helmholtz'` | Diffraction operator |
| `dealias` | `bool` | Apply a 2/3 spectral filter, not exact cubic dealiasing |

`splitting_order` and `dealias` are split-step options. `wide_angle` requires
split-step; `helmholtz` requires `stepper='pade'` or `stepper='lanczos'`.

| Iterative / exponential option | Default | Meaning |
|---|---|---|
| `linear_rtol` | `1e-6` | Required unpreconditioned relative residual |
| `linear_maxiter` | `50` | GMRES restart cycles |
| `linear_restart` | `20` | Krylov dimension per cycle |
| `linear_warm_start` | `True` | Start implicit solves from the incoming field |
| `stage_preconditioner` | `'diffraction'` | Gauss/Radau reference; `'mean_medium'` includes stage mean index and absorption |
| `pade_order` | `4` | Rational degree, 1–6 |
| `pade_rotation` | `pi/6` | Branch rotation, strictly between 0 and pi |
| `exponential_backend` | `'adaptive_taylor'` | Cost-selected degree/scaling; `'fixed_taylor'` retains the original action |
| `exponential_rtol` | `1e-12` | Local Taylor-tail budget, not a global error guarantee |
| `exponential_max_substeps` | `256` | Maximum scaled Taylor actions per Magnus exponential |
| `krylov_dim` | `32` | Maximum Hermitian Lanczos basis size |
| `krylov_rtol` | `1e-6` | Nested-subspace refinement indicator tolerance |

### `PMLConfig`

| Field | Meaning |
|---|---|
| `width_x`, `width_y` | Layer depth in grid points; `0` disables |
| `strength` | Peak absorption |
| `order` | Polynomial profile order (default `2`) |
| `use_complex_stretching` | Absorb in the operator rather than as a potential |

### `ParaxialWaveSolver.solve`

```python
solve(psi_0, z_0=0.0, medium=None, save_every=1, return_history=True,
      observable_fn=None, checkpoint=True, operators=None,
      donate_psi_0=False)
```

Returns `(psi_final, psi_history)`. `psi_history` is `None` when
`return_history=False`. The solver takes `nz` steps of size `dz` from `z_0`, so
it finishes at `z_0 + nz * dz`; chaining runs by passing the previous end as the
next `z_0` reproduces the same step sequence up to floating-point effects,
provided the callback describes the same physical medium. An operator override
for `dz` also changes these coordinates.

`psi_0` is an `(nx, ny)` array; any other shape raises `ValueError`, and a batch
of fields is propagated with `jax.vmap`. Real or narrower dtypes are promoted to
the complex dtype of the active precision. `save_every` must be a positive integer
divisor of `nz`. History includes the initial plane and excludes the final
plane; evaluate an observable on `psi_final` separately when it is needed.
Passing an `observable_fn` does not enable history when `return_history=False`.
Implicit steps that fail their residual checks return NaNs; see the
[diagnostics guide](docs/implicit_solvers.md#linear-solves-and-failure-behavior).

### `ParaxialWaveSolver.build_operators`

```python
operators = solver.build_operators({'k0': k0, 'n0': n0, 'dz': dz})
psi_final, _ = solver.solve(psi_0, operators=operators, return_history=False)
```

Only `k0`, `n0`, and `dz` are recognized. Omitted entries use the simulation
configuration; pass `k0=2*pi/wavelength` to vary the wavelength. The returned
dictionary is a JAX pytree and should be passed as a whole. Traced overrides
must remain physically valid; the builder does not rerun config validation.

### Linear and rational utilities

These utilities are available from their `src` modules, not top-level exports:

| Import from | Function | Result |
|---|---|---|
| `paraxial_wave_solver.src.linear_solvers` | `solve_linear_system(matvec, rhs, preconditioner=None, *, rtol=1e-6, maxiter=50, restart=20)` | `LinearSolveResult(solution, relative_residual, converged)` |
| `paraxial_wave_solver.src.rational` | `pade_coefficients(phase, order=4, rotation=pi/6)` | Ascending-power numerator and denominator coefficients |
| `paraxial_wave_solver.src.rational` | `polynomial_action(coefficients, matvec, field)` | Polynomial applied using Horner's rule |
| `paraxial_wave_solver.src.rational` | `pade_multiplier(normalized_eigenvalue, numerator, denominator, rotation)` | Scalar rational response for eigenvalues of `H/k**2` |

See the [implicit guide](docs/implicit_solvers.md) for conventions, examples,
convergence checks, and the difference between linear residual and approximation
error. The low-level linear utility returns the candidate even on failure.

### `ensemble_solve`

```python
ensemble_solve(solver, psi_0, keys, *, chunk_size=None, return_history=False,
               **solve_kwargs)
```

Returns `(psi_final, history)` as `solve` does, with a leading realization axis
prepended to every array. `return_history` defaults to `False` here, in
contrast to `solve`, because an ensemble of histories is rarely wanted; pass an
`observable_fn` to record diagnostics over `z` instead. `donate_psi_0` is
rejected, since `psi_0` is shared across realizations.

### Beams

`gaussian_beam`, `laguerre_gaussian_beam(p, l)` and
`hermite_gaussian_beam(n, m)` share the arguments `w0`, `z`, `power`, `x0`, `y0`
and `envelope_only`. `gaussian_beam` is peak-normalized to 1; the LG and HG
modes are normalized to unit total power. Passing `power` rescales any of them.

## Examples

Run these after `pip install -e .`:

| Script | What it does |
|---|---|
| `implicit_tuning.py` | Warm starts and residual tolerance sweeps against checked field references |
| `stage_preconditioning.py` | Gauss/Radau preconditioner timing and accuracy comparison |
| `magnus_actions.py` | Fixed versus selected Taylor work, accuracy, and warm runtime |
| `medium_interpolation.py` | Sample refinement and one-sided layered-medium propagation |
| `collocation_convergence.py` | Gauss-4 and Radau-5 convergence against a reference ODE |
| `solver_benchmarks.py` | Independent accuracy references, synchronized runtime, compiler memory, and matched-error reports |
| `square_root_actions.py` | Krylov dimension refinement and dense full-index reference |
| `magnus_convergence.py` | Magnus-4 convergence against an independent ODE reference |
| `adaptive_propagation.py` | Adaptive tolerance refinement against an analytic solution |
| `etdrk4_convergence.py` | ETDRK4 and Strang step refinement against a dense matrix exponential |
| [`etdrk4_convergence.ipynb`](examples/etdrk4_convergence.ipynb) | Executed notebook with error tables, convergence assertions, and a plot |
| `implicit_propagation.py` | CN step refinement and Padé degree refinement against independent dense references |
| `simple_beam.py` | Gaussian beam in vacuum against the analytical mode |
| `hermite_gaussian.py` | HG₁₁ mode |
| `laguerre_gaussian.py` | Four LG modes at 632.8 nm, in float64 |
| `aperture_diffraction.py` | Square aperture against the Fresnel integrals |
| `random_media.py` | Propagation through a random medium |
| `pml_comparison.py` | Absorbing layer versus coordinate stretching |
| `turbulence_propagation.py` | LG superposition through Von Karman turbulence |
| `kerr_self_focusing.py` | Self-focusing and filtering; separate smooth linear-medium order study |
| `turbulence_diagnostics.py` | Beam quality vs turbulence strength, measured in-loop |
| `adjoint_sensitivity.py` | Sensitivity maps and phase-mask inverse design, via `jax.grad` |
| `turbulence_ensemble.py` | Monte-Carlo ensemble statistics with bootstrap error bars |
| `demo.ipynb` | Notebook walkthrough of spectral split-step and FD/RK4 |
| `turbulence_ensemble.ipynb` | Derivation and demonstration of ensemble statistics |

```bash
python examples/simple_beam.py
```

## Project structure

```
paraxial_wave_solver/
├── paraxial_wave_solver/
│   ├── __init__.py         # Public API
│   ├── src/
│   │   ├── config.py       # Configuration dataclasses and conventions
│   │   ├── operators.py    # Laplacian operators
│   │   ├── pml.py          # PML profile generation
│   │   ├── diagnostics.py  # Beam quality and ensemble measures
│   │   ├── ensemble.py     # Chunked Monte-Carlo driver and bootstrap
│   │   ├── solvers.py      # Propagation loop, explicit kernels, solver
│   │   ├── adaptive.py     # Host step-doubling controller and diagnostics
│   │   ├── magnus.py       # CF4 and matrix-free exponential actions
│   │   ├── krylov.py       # Hermitian square-root actions
│   │   ├── exponential.py  # ETDRK4 coefficients and kernel
│   │   ├── steppers.py     # Implicit CN and Padé kernels
│   │   ├── linear_solvers.py # Residual-checked matrix-free GMRES
│   │   ├── validation.py   # Input checks and failure marking
│   │   ├── rational.py     # Padé coefficients and polynomial actions
│   │   └── utils.py        # Analytical beams and random media
│   └── tests/
│       ├── conftest.py
│       ├── test_beams.py
│       ├── test_diagnostics.py
│       ├── test_ensemble.py
│       ├── test_gradients.py
│       ├── test_implicit.py
│       ├── test_regressions.py
│       ├── test_examples.py
│       ├── test_media.py
│       ├── test_numerics.py
│       ├── test_operators.py
│       ├── test_solvers.py
│       └── test_validation.py
├── examples/
│   ├── _plotting.py        # Shared figure helpers
│   └── ...                 # See the table above
├── docs/implicit_solvers.md # Implicit solver usage and validation
├── pyproject.toml          # Project metadata, pytest and ruff config
├── requirements.txt        # Dependency list, mirrors pyproject
└── LICENSE
```

## Testing

```bash
pytest
```

The suite is order-independent and may therefore be parallelised, as CI does:

```bash
pytest -n auto
```

Linting is configured in `pyproject.toml`:

```bash
ruff check .
```

The implicit tests use independent dense matrix exponentials and square roots,
FD plane-wave symbols, degree/step refinement, finite-difference gradient
checks, and deliberate solve failures. The regression tests cover parameter
overrides, optical-wavelength cancellation, and combined Kerr/complex-index
flows. Example checks validate the numerical claims in the new and corrected
examples. These small CPU checks are not large-grid or accelerator benchmarks.

### Continuous integration

`.github/workflows/ci.yml` runs `ruff` and then the suite on Python 3.10
through 3.13. The matrix is deliberately wide: the dependency pins have no
upper bound, so each interpreter resolves to a different JAX version, 3.10 to
0.6.2 and 3.12 and 3.13 to 0.11.1, and the workflow logs `pip list` so that
the resolved version is always recorded.

## License

MIT — see [LICENSE](LICENSE).
