from setuptools import Extension, setup

module = Extension("symnmfmodule", sources=["symnmf.c", "symnmfmodule.c"])

setup(
    name="symnmfmodule",
    version="1.0",
    description="Python C API wrapper for SymNMF",
    ext_modules=[module]
)
