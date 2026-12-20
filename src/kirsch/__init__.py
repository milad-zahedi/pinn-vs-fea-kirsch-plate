"""PINN vs FEA on the Kirsch plate with a circular hole.

Modules
-------
problem       problem data (geometry, load, material) and small helpers
exact         closed-form Kirsch solution and its self-checks
metrics       quadrature-based relative L2 errors
fea           gmsh mesh + scikit-fem plane-stress solver
pinn          DeepXDE physics-informed neural network (forward and inverse)
inverse_data  synthetic displacement measurements for the inverse problem
case2         unknown-load case: true load, sensors, FEA helpers
case2_pinn    unknown-load case: PINN and data-only network
paths         output folders (results/, figures/)
"""

__version__ = "1.0.0"
