__all__ = [
    "one_hot_encode",
    "one_hot_encode_single",
    "log_n_standardize",
    "standardize",
]

from typing import Any, Literal, Optional, Union, cast

import numpy as np
import pandas as pd
import torch
from numpy.typing import ArrayLike
from sklearn.preprocessing import StandardScaler

from move.core.typing import BoolArray, FloatArray, IntArray

PreprocessingOpName = Literal[
    "one_hot_encode", "log_and_standardize", "standardize", "none"
]


def _category_name(value: Any) -> str:
    return value if isinstance(value, str) else str(int(value))


def one_hot_encode(x_: ArrayLike) -> tuple[IntArray, dict[str, int]]:
    """One-hot encode a matrix with samples in its rows and features in its
    columns. Columns share number of classes.

    Args:
        x: a 1D or 2D matrix, can be numerical or contain strings

    Returns:
        A 3D one-hot encoded matrix (extra dim corresponds to number of
        classes) and a mapping between classes and corresponding codes
    """
    x: np.ndarray = np.copy(x_)
    if x.ndim == 1:
        x = x[:, np.newaxis]
    shape = x.shape
    # Build categories from non-NaN values only, so missingness is never a
    # category and NaN entries stay all-zero (missing)
    is_na = pd.isna(x) # Boolean mask for NaN values
    if x.dtype == object:
        x = x.astype(str)
    categories, codes = np.unique(x[~is_na], return_inverse=True) # Get unique categories and their corresponding codes for non-NaN values
    num_classes = len(categories)
    encoded_x = np.zeros((x.size, num_classes), dtype=np.uint8)
    encoded_x[np.flatnonzero(~is_na), codes] = 1 # Set the corresponding positions in the encoded matrix to 1 for non-NaN values
    encoded_x = encoded_x.reshape(*shape, num_classes)
    mapping = {
        _category_name(category): code for code, category in enumerate(categories)
    }
    return encoded_x, mapping


def one_hot_encode_single(mapping: dict[str, int], value: Optional[str]) -> FloatArray:
    """One-hot encode a single value given an existing mapping.

    Args:
        mapping: cateogry-to-code lookup dictionary
        value: category

    Returns:
        2D array
    """
    encoded_value = np.zeros((1, len(mapping)))
    if not pd.isna(value):
        code = mapping[str(value)]
        encoded_value[0, code] = 1
    return encoded_value


Indices = Optional[Union[IntArray, torch.Tensor]]


def log_n_standardize(
    x: np.ndarray, train_indices: Optional[Indices] = None
) -> FloatArray:
    """Apply base-2 logarithm. Then, center to mean and scale to unit variance.
    Convert NaN values to 0.

    Args:
        x: 2D array with samples in its rows and features in its columns
        train_indices: Array with indices corresponding to training data subset

    Returns:
        Tuple containing standardized output
    """
    logx = np.log2(x + 1)
    return standardize(logx, train_indices)


def standardize(x: np.ndarray, train_indices: Optional[Indices] = None) -> FloatArray:
    """Center to mean and scale to unit variance. Convert NaN values to 0.

    Args:
        x: 2D array with samples in its rows and features in its columns
        train_indices: Array with indices corresponding to training data subset

    Returns:
        Tuple containing standardized output
    """
    op = StandardScaler()
    if train_indices is None:
        scaled_x = op.fit_transform(x)
    else:
        # Standardize based only on training subset
        train_x = np.take(x, train_indices, axis=0)
        op.fit(train_x)
        # Apply transformation to all data
        scaled_x = op.transform(x)
    # Fill NaNs with zeros
    return fill(cast(FloatArray, scaled_x))


def fill(x: np.ndarray) -> FloatArray:
    """Replace NaNs with zeroes.

    Args:
        x: Array

    Returns:
        Array with no NaNs"""
    x[np.isnan(x)] = 0
    return x
