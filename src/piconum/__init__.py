"""
piconum: modular, readable and easy to use numerical methods
"""

from importlib.metadata import PackageNotFoundError, version

from . import ivp

try:
    __version__ = version("piconum")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = ["__version__", "ivp"]
