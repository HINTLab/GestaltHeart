"""Settings shared by all tests."""

import os

# The matrix products of MKL can differ in the last bits between two runs of the same code, depending on how the
# memory is aligned and on the number of threads.  This setting makes them reproducible.  Both settings must be in
# the environment before torch is imported, which is why they are here and not in a fixture.
os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")
# One thread: reductions split over threads (the weight gradient of a LayerNorm, for example) are summed in an order
# that depends on the number of threads.  The goldens are recorded with one thread too.
os.environ.setdefault("OMP_NUM_THREADS", "1")
