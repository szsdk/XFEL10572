# Source from the checkout root to use the locked project environment.
export PYTHONPATH="$PWD/src:/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/XFEL10572/src"
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
