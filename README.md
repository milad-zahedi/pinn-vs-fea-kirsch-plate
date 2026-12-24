# PINN vs FEA on the Kirsch plate with a hole

A small, fully reproducible comparison of a **physics-informed neural network (PINN)** with the
**finite element method (FEA)** on a problem with a known exact answer: a plate with a circular
hole under uniaxial tension (Kirsch, 1898; stress concentration factor Kt = 3).

Three questions are studied on the same geometry, on the same CPU:

1. **Forward problem (known load).** How accurate and how fast are FEA (linear T3 and quadratic T6
   triangles, mesh-convergence series) and a PINN, measured against the exact solution?
2. **Inverse problem (unknown material).** Recover Young's modulus E and Poisson's ratio nu from
   16 noisy displacement measurements: one PINN training run vs FEA inside a least-squares optimizer.
3. **Unknown load (case 2).** The edge load is unknown; only 12 strain rosettes (1 MPa noise) are
   available. Predict the peak stress at the hole with FEA (guessed or fitted load), a data-only
   neural network, and a PINN that is given no load information at all.

![Unknown load: peak stress estimates](figures/4_unknown_load/case2_peak_estimates.png)

## Problem

| Quantity | Value |
|---|---|
| Model | quarter plate (two symmetry planes), plane stress, linear elasticity |
| Hole radius a | 10 mm |
| Half width L | 50 mm (L / a = 5) |
| Remote stress S | 100 MPa along x |
| Material | E = 210 GPa, nu = 0.3 |

**Case 1 (forward and inverse).** The exact Kirsch stresses of the infinite plate are applied as
tractions on the outer edges x = L and y = L. The exact solution is then exact for the finite
domain as well, so every error below is a true discretisation or training error
(Kt = 3.000 at (0, a)). The exact solution is checked numerically in
`results/exact_checks.json` (equilibrium residual 2.9e-8 MPa/mm with central differences,
Hooke's law mismatch 5.3e-10, hole traction 7.1e-14 MPa).

**Case 2 (unknown load).** Same plate, free hole and free top edge. The right edge carries a
normal load concentrated near the symmetry line,
p(y) = S (0.4 + 1.6 exp(-(y / 12.5 mm)^2)) (mean 75.45 MPa), which is hidden from all methods.
Twelve rosettes at r >= 2a give the three stress components with 1 MPa Gaussian noise. The
reference peak stress sigma_xx(0, a) = 356.3 MPa comes from T6 FEA with the true load
(355.5, 356.0, 356.3 MPa for h_hole = a/16, a/24, a/32).

## Methods

**FEA** (`src/kirsch/fea.py`): gmsh mesh graded towards the hole (size h_hole at the hole,
6 h_hole at 2.5a, capped at L/4), scikit-fem plane-stress solver with P1 (T3) or P2 (T6)
triangles; curved 6-node elements for the convergence series. Kt is read from the
L2-projected nodal stress at (0, a), as most FEA post-processors show it. Errors are relative
L2 norms integrated with the quadrature of each mesh.

**PINN** (`src/kirsch/pinn.py`, DeepXDE with the PyTorch backend, float32, CPU):
- mixed formulation: the network maps (x/L, y/L) to (ux, uy, sxx, syy, sxy) in non-dimensional form;
- loss = equilibrium (2) + plane-stress Hooke's law (3) residuals + traction boundary conditions
  (free hole; exact Kirsch tractions on the outer edges in case 1);
- symmetry conditions imposed exactly through the output transform
  (ux = X N0, uy = Y N1, sxy = X Y N4);
- fully connected network 2-50-50-50-50-5, tanh, Glorot normal (8055 weights);
- 3000 domain + 800 boundary points + 1800 extra points near the hole (5600 in total), seed 0;
- Adam (lr 1e-3) followed by L-BFGS;
- errors are integrated with the quadrature points of the finest T6 mesh, so FEA and PINN are
  measured with the same rule.

**Inverse problem** (`src/kirsch/inverse_data.py`): 16 points at r >= 1.2a, displacements from the
exact solution plus Gaussian noise of 0, 1 or 5 % of the RMS displacement; starting guess
E = 100 GPa, nu = 0.2 for both methods.
- PINN: log(E/E0) and nu are trainable variables; the measurements are added as loss terms.
- FEA baseline: `scipy.optimize.least_squares` over (log E, nu); each evaluation is one T6 solve
  (h_hole = a/8, straight-sided mesh so the displacements can be probed at the points).

**Case 2** (`src/kirsch/case2.py`, `src/kirsch/case2_pinn.py`):
- FEA with a guessed uniform load of the correct total force (a load-cell reading);
- FEA + load identification: the load is a sum of N shape functions (uniform; polynomial
  c0 + c1 (y/L)^2 + c2 (y/L)^4; 10 strips), N unit-load solves and a linear least-squares fit
  to the 12 rosettes;
- data-only network: the same network trained on the 12 rosettes only (no physics);
- PINN: physics + free hole + free top edge + symmetry + the 12 rosettes; nothing is imposed on
  the loaded edge.

## Results

All numbers below are copied from the files in `results/` (full training runs). Hardware:
Intel Core i7-7660U (2 cores, 2.5 GHz), 16 GB RAM, CPU only. **Times are hardware-dependent**
and are given only to compare the methods with each other on the same machine.

### 1. Forward problem

| Method | Kt | Kt error % | L2 error u % | L2 error sigma % | Time [s] | Size |
|---|---|---|---|---|---|---|
| Exact (Kirsch) | 3.0000 | 0 | 0 | 0 | - | closed form |
| FEA T6, h_hole = 2.50 mm | 2.9019 | -3.27 | 0.045 | 0.947 | 0.14 | 99 el, 452 dof |
| FEA T6, h_hole = 1.25 mm | 2.9693 | -1.02 | 0.009 | 0.380 | 0.20 | 267 el, 1164 dof |
| FEA T6, h_hole = 0.31 mm | 2.9981 | -0.06 | 0.000 | 0.028 | 2.64 | 3625 el, 14860 dof |
| FEA T3, h_hole = 1.25 mm | 2.8569 | -4.77 | 0.708 | 4.300 | 0.11 | 267 el, 316 dof |
| FEA T3, h_hole = 0.31 mm | 2.9576 | -1.41 | 0.054 | 1.163 | 0.60 | 3625 el, 3806 dof |
| PINN (Adam 2000 + L-BFGS) | 2.9224 | -2.59 | 0.586 | 0.502 | 2173.7 | 8055 weights, 5600 points, 11683 it |

FEA time = meshing + assembly + solve (best of 3, after a warm-up run). PINN time = training
only (error logging and library import excluded). Full table: `results/summary_case1.md`,
all 18 meshes: `results/fea_convergence.csv`.

Compression side of the hole, at (a, 0), where the exact hoop stress (= sigma_yy there) is
-100 MPa: the finest T6 mesh gives -99.8 MPa, the PINN -86.9 MPa (13 % off). This is the largest
stress error of the PINN in the plate, so a small field error can still hide a local weak spot.
(Added after a reader's question.)

### 2. Inverse problem: E and nu from 16 displacement points

| Method | Noise % | E [GPa] | E error % | nu | nu error % | Time [s] |
|---|---|---|---|---|---|---|
| FEA + least squares (18 solves) | 0 | 209.91 | -0.04 | 0.3001 | +0.02 | 1.4 |
| PINN (one training run) | 0 | 209.77 | -0.11 | 0.3008 | +0.27 | 2443.3 |
| FEA + least squares (18 solves) | 1 | 210.18 | +0.09 | 0.2988 | -0.40 | 1.4 |
| PINN (one training run) | 1 | 210.14 | +0.07 | 0.2995 | -0.16 | 2528.1 |
| FEA + least squares (21 solves) | 5 | 211.28 | +0.61 | 0.2937 | -2.10 | 1.7 |
| PINN (one training run) | 5 | 211.37 | +0.65 | 0.2931 | -2.29 | 2190.9 |

True values E = 210 GPa, nu = 0.3. The PINN also returns the full field (stress L2 error 0.31,
0.25 and 0.52 % for 0, 1 and 5 % noise).

### 3. Unknown load, 12 rosettes

| Method | Peak sigma_xx(0, a) [MPa] | Error % | Time [s] |
|---|---|---|---|
| Reference: T6 FEA with the true load | 356.3 | - | - |
| FEA, guessed uniform load (correct total force) | 252.9 | -29.03 | 0.64 |
| FEA + fit, uniform load (1 unknown) | 275.3 | -22.72 | 0.60 |
| FEA + fit, polynomial load (3 unknowns) | 357.3 | +0.27 | 1.79 |
| FEA + fit, 10 strip loads (10 unknowns) | 355.1 | -0.33 | 6.00 |
| Data-only network (no physics) | -15.5 | -104.36 | 9.3 |
| PINN (physics + rosettes, no load information) | 347.8 | -2.38 | 1906.5 |

Full table with sensor misfits: `results/case2/summary_case2.md`.

Note: a good peak does not mean a good load. The 3-parameter polynomial fit matches the peak but
not the load shape (about 160 MPa at y = 0 vs 200 MPa true, and 135 MPa at y = L vs 40 MPa true;
sensor RMS misfit 8.5 MPa). The 10-strip fit (misfit 0.7 MPa) and the PINN recover the true shape.

### Summary of findings

- With a known load, FEA is both faster and more accurate here: quadratic elements reach a
  Kt error of -0.06 % in 2.64 s, while the PINN reaches -2.59 % after about 36 minutes of training.
- For the inverse problem both approaches identify E and nu to the same accuracy; the error is
  set by the measurement noise, not by the method. FEA inside an optimizer needs 1.4-1.7 s,
  the PINN 36-42 minutes, but the PINN gets the field and the material in one run without
  an outer optimization loop.
- When the load is unknown, FEA with a plausible but wrong load misses the peak by 29 %. The
  PINN, given only physics and 12 sparse sensors, predicts the peak within 2.4 %. A network
  trained on the same 12 sensors without physics fails completely. FEA combined with a load
  identification (a few unit-load solves and a least-squares fit) is again the most accurate
  and fastest option for the peak, provided the load can be described by a few shape functions;
  with only 3 shape functions the peak was right but the recovered load shape was not.

## Figures

### 1. Problem

![Problem setup](figures/1_problem/problem_setup.png)

### 2. Forward problem (known load)

| | |
|---|---|
| ![Error vs time](figures/2_forward/forward_error_vs_time.png) | ![sigma_xx along x = 0](figures/2_forward/forward_sxx_line.png) |

![Field maps: exact, FEA and PINN](figures/2_forward/forward_field_maps.png)

### 3. Inverse problem (E and nu)

![E and nu vs time](figures/3_inverse/inverse_E_vs_time.png)

### 4. Unknown load (12 rosettes)

| | |
|---|---|
| ![Peak estimates](figures/4_unknown_load/case2_peak_estimates.png) | ![Peak vs time](figures/4_unknown_load/case2_peak_vs_time.png) |

![Field maps for the unknown-load case](figures/4_unknown_load/case2_field_maps.png)

## Reproduce

Tested with Python 3.9.6 and the exact versions in `requirements.txt` (numpy 1.26, PyTorch 2.2,
DeepXDE 1.15, scikit-fem 11, gmsh 4.15); other versions are untested.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                         # under a minute
bash run_all.sh --quick        # every step, few PINN iterations, ~6 min, writes to quick_run/
bash run_all.sh                # full settings (each PINN training takes 30-45 min on 2 cores)
```

Scripts (run from the repository root, in this order):

| Script | What it does |
|---|---|
| `scripts/00_problem_figure.py` | problem sketch |
| `scripts/01_exact_checks.py` | numerical checks of the exact solution |
| `scripts/02_fea_convergence.py` | FEA T3/T6 convergence series (18 meshes) and the reference quadrature |
| `scripts/03_pinn_forward.py` | PINN forward run (Adam 2000 + L-BFGS max 15000) |
| `scripts/04a_inverse_pinn.py` | PINN inverse runs for 0, 1, 5 % noise (Adam 2000 + L-BFGS max 12000) |
| `scripts/04b_inverse_fea.py` | FEA + least squares inverse baseline |
| `scripts/05_summary_case1.py` | case-1 tables and figures |
| `scripts/06_field_maps.py` | field maps exact / FEA / PINN |
| `scripts/10_case2_reference.py` | case-2 reference solution and rosette readings |
| `scripts/11_case2_fea.py` | case-2 FEA with guessed and fitted loads |
| `scripts/12_case2_pinn.py --mode pinn\|data` | case-2 PINN (Adam 2000 + L-BFGS max 15000) and data-only network (Adam 5000) |
| `scripts/13_case2_summary.py` | case-2 table and figures |

The PINN scripts accept `--quick` (a few hundred iterations, same network, points and losses)
for a fast check that everything runs; the numbers of a quick run are of course not the
published ones. Quick runs must write to a separate folder: set `KIRSCH_OUT=<folder>` (or use
`run_all.sh --quick`, which does this). The summary scripts (05, 06, 13) only read result files
and regenerate all tables and figures from the committed results in a few seconds.

Determinism: meshing and the FEA solves are deterministic and reproduce the committed FEA
numbers exactly (timings aside). PINN runs are seeded (seed 0), but floating-point results of
long trainings can differ slightly between machines and library versions.

## Repository layout

```
src/kirsch/      problem data, exact solution, FEA, PINN, inverse data, case-2 helpers
scripts/         numbered entry points (outputs to results/ and figures/)
results/         result files of the full runs (csv, json, md, small npz fields)
figures/         figures generated from results/, grouped by study (1_problem ... 4_unknown_load)
tests/           pytest: exact solution, FEA convergence, inputs, PINN smoke tests
```

Model weights (`*.pt`) and two regenerable quadrature files are not committed
(`scripts/02` and `scripts/10` recreate them).

## Limitations

- One geometry, one material, 2D plane stress, linear elasticity. The exact solution makes the
  benchmark clean but also easy for FEA.
- One network architecture and one training schedule per case, one random seed; no
  hyperparameter search. A different setup (e.g. adaptive sampling, loss weighting, GPU) could
  change the PINN timings and accuracy substantially.
- All timings come from a single 2-core laptop CPU without GPU. The PINN runs and the FEA
  inverse runs were made while another PINN training was using the second core. A later re-run
  of the FEA scripts on the same machine reproduced all FEA results exactly, with run times
  that differed by up to a factor of 4 (faster for the convergence series and the inverse fit,
  slightly slower for case 2). The committed times are those of the original runs; treat all
  times as order-of-magnitude comparisons.
- FEA Kt is the projected nodal stress; with linear triangles this value is not monotone under
  refinement (T3, h_hole = 0.42 mm: -0.20 %; h_hole = 0.31 mm: -1.41 %), while the field L2
  error decreases monotonically.
- Case 2 uses synthetic sensor data generated with the same FEA model (no model error), and
  the load-fitting FEA variants assume the load shape can be described by a few functions.
- The PINN peak in case 2 is the value at the last logging step (iteration 16750; training
  stopped at 16758).

## References

- G. Kirsch (1898). Die Theorie der Elastizität und die Bedürfnisse der Festigkeitslehre.
  Zeitschrift des Vereines deutscher Ingenieure 42, 797-807.
- M. Raissi, P. Perdikaris, G. E. Karniadakis (2019). Physics-informed neural networks: a deep
  learning framework for solving forward and inverse problems involving nonlinear partial
  differential equations. Journal of Computational Physics 378, 686-707.
  doi:10.1016/j.jcp.2018.10.045
- L. Lu, X. Meng, Z. Mao, G. E. Karniadakis (2021). DeepXDE: A deep learning library for solving
  differential equations. SIAM Review 63(1), 208-228. doi:10.1137/19M1274067
- T. Gustafsson, G. D. McBain (2020). scikit-fem: A Python package for finite element assembly.
  Journal of Open Source Software 5(52), 2369. doi:10.21105/joss.02369
- C. Geuzaine, J.-F. Remacle (2009). Gmsh: A 3-D finite element mesh generator with built-in
  pre- and post-processing facilities. International Journal for Numerical Methods in
  Engineering 79(11), 1309-1331. doi:10.1002/nme.2579

## Author

Milad Zahedi. MIT License, see [LICENSE](LICENSE). If you use this work, please cite it as described in
[CITATION.cff](CITATION.cff).
