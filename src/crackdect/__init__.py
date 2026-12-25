import os
os.environ["NUMBA_DISABLE_JIT"] = "1"

from .crack_detection import detect_cracks, detect_cracks_bender, detect_cracks_glud
from .imagestack import ImageStack, ImageStackSQL
from .io import *
from .stack_operations import *

__version__ = '0.2'