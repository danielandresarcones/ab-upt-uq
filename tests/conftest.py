"""Test-session setup.

Pin BLAS/OpenMP to one thread before numpy/PETSc are imported: multithreaded
reductions change the floating-point summation order, so FE results would differ at
round-off level between runs. The Snakemake rules pin threads the same way, so tests
see exactly the bit-reproducible behaviour of the production pipeline.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
