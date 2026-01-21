# File: src/models/__init__.py

# Expose the classes from the individual files
from .otsu import OtsuBinarizer
from .sauvola import SauvolaBinarizer

# (Optional) Define what gets imported if someone uses "from src.models import *"
__all__ = [
    "OtsuBinarizer",
    "SauvolaBinarizer"
]