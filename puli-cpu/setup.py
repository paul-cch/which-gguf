import platform
import sys

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

if sys.platform != "linux" or platform.machine() != "x86_64":
    raise RuntimeError("puli-cpu currently supports Linux x86-64 with AVX2 and FMA.")

setup(
    ext_modules=[
        Pybind11Extension(
            "puli_cpu._kernels",
            ["puli_cpu/kernels.cpp"],
            cxx_std=17,
            extra_compile_args=["-O3", "-mavx2", "-mfma", "-fopenmp"],
            extra_link_args=["-fopenmp"],
        )
    ]
)
