import os as _os

# Cap native math/vision thread pools BEFORE numpy / OpenCV are imported.
# numpy's OpenBLAS backend and OpenCV both size their pools to the CPU count
# at load time; on a many-core host (e.g. 64 cores) that is ~130 OS threads
# per process and a large baseline RSS, for no benefit on our single-frame
# workload. These env vars are read when the libraries initialise, so they
# must be set here in the package __init__ — the first code that runs on
# import, before `import numpy` / `import cv2` anywhere in the package.
# `setdefault` keeps any value the operator already exported.
_threads = _os.environ.get("MCP_CAMERA4SCREEN_CV_THREADS", "4")
for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    _os.environ.setdefault(_var, _threads)

__version__ = "0.1.0"
