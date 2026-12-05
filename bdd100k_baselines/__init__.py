"""Additive BDD100K + YOLOv8 baseline integrations.

This package deliberately lives beside the legacy classification baseline
scripts.  Importing it does not alter their command-line interfaces or their
runtime behaviour.
"""

from .cli import main

__all__ = ["main"]
