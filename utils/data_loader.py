"""Wrapper module so scripts can import `utils.data_loader`."""

from data_loader import load_dataset, build_input_text

__all__ = ["load_dataset", "build_input_text"]
