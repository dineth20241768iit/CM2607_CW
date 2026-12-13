# CM2607 Advanced Mathematics for Data Science: Coursework Part 01

| | |
|---|---|
| **Student** | A.A Dineth Induwara |
| **RGU index** | `[RGU_INDEX]` |
| **Module / year** | CM2607, 2026/27 Semester 1 |
| **Module coordinator** | Prashan Rathnayaka |
| **Deadline** | 14 December 2026, 12:00 noon |

## 2. How to reproduce the results

The notebook runs top to bottom with no manual steps and no external data files. And note that this was created in vscode with the jupyter plugin. Therefore, there are no IDE specific files or settings.

**Environment**

| Item | Version |
|---|---|
| Python | `[3.15: confirm with uv run python --version]` |
| NumPy | 2.5.5 |
| SymPy | 1.14.0 |
| SciPy | `[version]` |
| Matplotlib | `[version]` |
| Jupyter kernel | `ipykernel`, in VS Code with the Jupyter extension |

Versions are managed with [uv](https://docs.astral.sh/uv/). If `pyproject.toml` and `uv.lock` are included, the environment can be recreated with:

```powershell
uv sync
```

## 3. Notebook layout

| Section | Content |
|---|---|
| Setup cell | Imports, plot defaults, library versions |
| **1 Task 01: Optimisation** | (a) SymPy gradient and Hessian; (b) BFGS; (c) Hessian-eigenvalue classification; (d) contour plot with path; (e) sensitivity to the coefficient |
| **2 Task 02: Initial-value problem** | Analytic solution and SymPy verification; `solve_ivp` and error analysis; plots; the integral *A* |
| **3 Task 03: Fourier series** | Coefficients and SymPy verification; NumPy partial sums; interior RMS convergence; Gibbs phenomenon |

## 4. Steps taken and key results

### Task 01: L(x, y) = (x−2)² + 2(y+1)² + xy + 0.1(x⁴ + y⁴)

1. **Derivatives (SymPy).** The coefficient 0.1 is entered as `Rational(1, 10)` to keep arithmetic exact.
   ∇L = (2(x−2) + y + 0.4x³, 4(y+1) + x + 0.4y³), and H = [[2 + 1.2x², 1], [1, 4 + 1.2y²]].
   det H = 7 + 4.8x² + 2.4y² + 1.44x²y² ≥ 7 and tr H > 0 for all (x, y), so H is positive definite everywhere and L is **strictly convex**. Any stationary point is therefore the unique global minimum.
2. **Numerical solve.** `scipy.optimize.minimize`, method BFGS, with the exact gradient passed as `jac`. Start (0, 0). Stopping criterion: ‖∇L‖∞ < `gtol` = 10⁻¹⁰.
   Result: **x\* = 1.6753969140, y\* = −1.2318992048**, ‖∇L‖₂ = 3.96×10⁻¹², L\* = −0.8327953588, after 10 iterations.
   Independent check: Newton's method with the exact Hessian reaches the same point (difference 8.4×10⁻¹³).
3. **Classification.** The Hessian eigenvalues at the point are 4.569 and 6.620, both positive, so it is a strict local minimum. Combined with step 1, it is the global minimum. Condition number ≈ 1.45.
4. **Contour plot.** 400×400 grid on [−3, 3] × [−3, 2], with the start, the BFGS iterates and the minimum marked.
5. **Sensitivity.** The optimum was recomputed with the coefficient 0.1 replaced by 0.08 and 0.12.

   | c | x\* | y\* | L\* |
   |---|---|---|---|
   | 0.08 | 1.76205 | −1.27478 | −1.05614 |
   | 0.10 | 1.67540 | −1.23190 | −0.83280 |
   | 0.12 | 1.60525 | −1.19601 | −0.64488 |

   Increasing the coefficient shrinks both parameters toward 0. The central finite difference gives dp\*/dc ≈ (−3.92, 1.97). The analytic implicit-function-theorem value, −H⁻¹∂ᶜ∇L, is (−3.87, 1.95).

### Task 02: dC/dt = 4e^(−0.3t) − 0.5C, C(0) = 1, 0 ≤ t ≤ 12

1. **Analytic solution.** Integrating factor e^(0.5t) gives **C(t) = 20e^(−0.3t) − 19e^(−0.5t)**. SymPy confirms a zero ODE residual and C(0) = 1, and `dsolve` returns the same expression.
2. **Numerical solution.** `solve_ivp`, method DOP853 (explicit Runge–Kutta, order 8; the problem is not stiff), `rtol = 1e-10`, `atol = 1e-12`, evaluated on 241 equally spaced points.
   **Maximum absolute error = 1.43×10⁻¹⁰** (at t ≈ 1.65), using 359 right-hand-side evaluations.
   A tolerance study (RK45 and DOP853, rtol 10⁻⁴ to 10⁻¹⁰) shows the error falls with the tolerance.
3. **Plots.** Analytic and numerical solutions on shared axes, plus a log-scale plot of absolute error against time. The solution peaks at t = 5 ln(9.5/6) ≈ 2.30 with C ≈ 4.02.
4. **Integral.** A = ∫₀¹² C dt = (200/3)(1 − e^(−3.6)) − 38(1 − e^(−6)) ≈ **26.93928**. `scipy.integrate.quad` agrees to double-precision rounding. A is the area under the concentration curve, the cumulative exposure over the 12 time units. The brief gives no units, so none are claimed.

### Task 03: sawtooth f(x) = x on (−π, π), period 2π

1. **Coefficients.** Convention f ~ a₀/2 + Σ(aₙ cos nx + bₙ sin nx). By symmetry a₀ = aₙ = 0, and integration by parts gives **bₙ = 2(−1)ⁿ⁺¹/n**. SymPy integration confirms this for n = 1 to 6 (the brief asks for at least 4).
2. **Partial sums (NumPy only).** Sₙ(x) = Σ bₖ sin kx, evaluated as a vectorised matrix product. The grid has 4001 points on [−π, π], about 80 points per period of the fastest oscillation at N = 50. Plots shown for N = 3, 10 and 50.
3. **Interior convergence.** RMS error on [−0.9π, 0.9π] for N = 1 to 60: 0.795 at N = 1, 0.141 at N = 10, 0.0246 at N = 60. The log-log slope for N ≥ 10 is **−0.96**, i.e. roughly O(1/N). This is expected because the periodic extension has a jump, so bₙ ~ 1/n.
4. **Gibbs phenomenon.** Plots for N = 10, 30 and 100 on [0.8π, π]. The error at the peak is 0.558, 0.562 and 0.562 respectively. It does not decay, and the limit is 2 Si(π) − π ≈ 0.5623 (about 9% of the jump 2π). The peak moves toward the jump, at about π − π/N, but its height does not shrink. So convergence is pointwise but not uniform near the discontinuity, while the L² (mean-square) error does go to 0.

## 6. Assumptions, choices and limitations

- **`minimize` finds a minimum, not an arbitrary stationary point.** For this L, convexity (shown in Task 1 step 1) guarantees that the only stationary point is the minimum. The Newton solve of ∇L = 0 is the independent check.
- **Tolerances (Task 2).** `rtol = 1e-10` and `atol = 1e-12` are deliberately tight, so the numerical error is far below anything visible on a plot.
- **Endpoints (Task 3).** At x = ±π the series converges to 0, the midpoint of the jump, and every Sₙ equals 0 there. The reference line f(x) = x is drawn across the closed interval for display only.
- **Grid choices (Task 3).** The grid sizes are justified by points per shortest wavelength. The RMS error is a discrete approximation to the continuous RMS (20001 points).
- **SciPy in Task 3.** The partial sums use NumPy only, as the brief requires. `scipy.special.sici` is used only to compute the theoretical Gibbs limit 2 Si(π), which is a reference value, not part of the approximation.
- **Reported precision.** All numbers are quoted to the precision printed in the notebook.

## 7. Acknowledgement of GenAI use (Category 5: Full AI)

I acknowledge use of **Claude** (Anthropic) from https://claude.ai to help me complete my assessment in the following ways:

- To help me understand the coursework brief and plan the work.
- To review my executed PDF and point out errors and areas to improve.
- To help set up the Python environment and fix PDF export problems.
- Other: To help me study the material before creating the ipynb file. 

**Prompts entered** (paraphrased where long) and how the output was used:

| Date | Prompt | How the generated content was used |
|---|---|---|
| 7 Dec 2026 | "explain the coursework and what is ahead of us" | Understanding the brief and the schedule. |
| 7–8 Dec 2026 | Questions about setting up uv, VS Code and Jupyter, and the PDF export errors. | Environment setup and export commands. |
| 9 Dec 2026 | Asked Claude to examine the exported PDF and list errors and areas for improvement. | A review list that I used to `[correct / amend: confirm]` the notebook. |

I understand that the viva will assess whether I can explain and defend every part of this work.