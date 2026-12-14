from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    """Skip extension build cleanly when no C compiler is available."""

    def build_extensions(self):
        try:
            super().build_extensions()
        except Exception as exc:
            print(
                f"Skipping optional fastdiar._median_kernel build ({exc}); "
                "using pure-Python heapq fallback."
            )


ext_modules = []
try:
    from Cython.Build import cythonize

    ext_modules = cythonize(
        [Extension("fastdiar._median_kernel", ["fastdiar/_median_kernel.pyx"])],
        compiler_directives={"language_level": "3"},
    )
except ImportError:
    pass

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt},
)
