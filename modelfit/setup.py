import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

# Apple clang has no OpenMP; without it the batch models just run on one thread.
OPENMP = [] if sys.platform == "darwin" else ["-fopenmp"]

ext = Pybind11Extension(
    "lcmodel",
    ["src/forwardshock.cpp",
     "src/injection.cpp",
     "src/internal.cpp",
     "src/module.cpp"],
    depends=["src/tessbin.hpp"],
    cxx_std=17,
    extra_compile_args=["-O3", "-march=native", *OPENMP],
    extra_link_args=OPENMP,
)

setup(name="lcmodel", ext_modules=[ext], cmdclass={"build_ext": build_ext})
