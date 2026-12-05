"""Scale benchmarks for classification federated model editing.

This package is intentionally additive.  It does not import any of the
legacy baseline entry points because those modules execute argparse and a
complete experiment at import time.
"""

from .protocol import EditProtocol, build_protocol

__all__ = ["EditProtocol", "build_protocol"]
