__all__ = ["DiscreteDataset", "ContinuousDataset", "MoveDataset"]

import operator
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal, Optional, Type, TypeVar, Union, cast

import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from move.core.exceptions import UnsetProperty
from move.core.logging import get_logger
from move.core.typing import EncodedData, IndicesDict, Split
from move.tasks.encode_data import EncodeData

logger = get_logger(__name__)

DataType = Literal["continuous", "discrete"]
Index = Union[int, tuple[str, int], tuple[int, int]]
T = TypeVar("T", bound="NamedDataset")

PerturbationType = Literal["value", "minimum", "maximum", "plus_std", "minus_std"]
RELATIVE_PERTURBATION_TYPES: tuple[PerturbationType, ...] = ("plus_std", "minus_std")


class NamedDataset(Dataset, ABC):
    """A dataset with a name and names for its features.

    Args:
        tensor: Data
        name: Name of the dataset
        feature_names: Name of each feature contained in dataset"""

    def __init__(
        self,
        tensor: torch.Tensor,
        dataset_name: str,
        feature_names: Optional[list[str]] = None,
    ) -> None:
        self.tensor = tensor
        self.name = dataset_name
        if feature_names is not None:
            self._validate_names(feature_names)
        else:
            feature_names = [f"{self.name}_{i}" for i in range(self.num_features)]
        self.feature_names = feature_names

    def __add__(self, other: "NamedDataset") -> "MoveDataset":  # type: ignore[override]
        return MoveDataset(self, other)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.tensor[index]

    def __len__(self):
        return self.tensor.size(0)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}("{self.name}")'

    def __str__(self) -> str:
        return self.name

    def _validate_names(self, feature_names: list[str]) -> None:
        num_feature_names = len(feature_names)
        if num_feature_names != self.num_feature_names:
            raise ValueError(
                f"Number of features ({self.num_features}) must match "
                f"number of feature names {len(feature_names)}."
            )
        if num_feature_names != len(set(feature_names)):
            raise ValueError("Duplicate feature names")

    @property
    @abstractmethod
    def data_type(self) -> DataType:
        """Either 'discrete' or 'continuous'."""
        raise NotImplementedError()

    @property
    def mapping(self) -> dict[str, int]:
        """Mapping of category name to its encoded (one-hot) index."""
        raise NotImplementedError()

    @property
    def num_features(self) -> int:
        """Number of columns in the underlying tensor."""
        return self.tensor.size(1)

    @property
    def num_feature_names(self) -> int:
        """Number of (unique) feature names, i.e., number of original features
        before any encoding was applied."""
        return self.num_features

    @classmethod
    def load(cls: Type[T], path: Path, indices: Optional[torch.Tensor] = None) -> T:
        """Load dataset.

        Args:
            path: Path to encoded data
            indices: Use to load only a subset of the data. Load all data if None.
        """
        enc_data = cast(EncodedData, torch.load(path, weights_only=False))
        if indices is not None:
            enc_data["tensor"] = enc_data["tensor"][indices, :]
        return cls(**enc_data)

    def select(self, feature_name: str) -> torch.Tensor:
        """Slice and return values corresponding to a single feature."""
        slice_ = self.feature_slice(feature_name)
        return self.tensor[:, slice_]

    def feature_slice(self, feature_name: str) -> slice:
        """Return a slice object containing start and end position of a feature
        in the dataset."""
        if feature_name not in self.feature_names:
            raise KeyError(f"{feature_name} not found")
        idx = self.feature_names.index(feature_name)
        num_classes = getattr(self, "num_classes", 1)
        start = idx * num_classes
        stop = (idx + 1) * num_classes
        return slice(start, stop)


class DiscreteDataset(NamedDataset):
    """A dataset for discrete values. Discrete data is expected to be a one-hot
    encoded tensor of three dimensions corresponding to number of samples,
    features, and classes."""

    def __init__(
        self,
        tensor: torch.Tensor,
        dataset_name: str,
        feature_names: Optional[list[str]] = None,
        mapping: Optional[dict[str, int]] = None,
    ):
        if tensor.dim() != 3:
            raise ValueError("Discrete datasets must have three dimensions.")
        *_, dim0, dim1 = tensor.shape
        self.original_shape = (dim0, dim1)
        self._mapping = mapping
        flattened_tensor = torch.flatten(tensor, start_dim=1)
        super().__init__(flattened_tensor, dataset_name, feature_names)

    @property
    def data_type(self) -> DataType:
        return "discrete"

    @property
    def mapping(self) -> dict[str, int]:
        if self._mapping is not None:
            return self._mapping
        return {str(i): i for i in range(self.num_classes)}

    @property
    def num_classes(self) -> int:
        """Number of categories each feature was one-hot encoded into."""
        return self.original_shape[1]

    @property
    def num_features(self) -> int:
        """Number of columns in the flattened tensor, i.e.,
        ``num_feature_names * num_classes``."""
        return operator.mul(*self.original_shape)

    @property
    def num_feature_names(self) -> int:
        """Number of original (unencoded) features."""
        return self.original_shape[0]

    def one_hot_encode(self, value: Union[str, float, None]) -> torch.Tensor:
        """One-hot encode a single value.

        Args:
            value: category"""
        if self.mapping is None:
            raise ValueError("Unknown encoding")
        encoded_value = torch.zeros(len(self.mapping))
        if not pd.isna(value):
            code = self.mapping[str(value)]
            encoded_value[code] = 1
        return encoded_value


class ContinuousDataset(NamedDataset):
    """A dataset for continuous values."""

    @property
    def data_type(self) -> DataType:
        return "continuous"


class MoveDataset(Dataset):
    """Multi-omics dataset composed of one or more datasets (both categorical
    and continuous).

    When indexed, returns a flat concatenation of the indexed elements of all
    constituent datasets.

    A MOVE dataset can have a perturbation in one of its features. This
    changes all the values of that feature. A perturbed dataset will return a
    tuple when indexed. In the first position, it will contain the original
    output as if there was no perturbation. The second element of the tuple
    will correspond to the output affected by the perturbation. Lastly, the
    third element is a boolean indicating whether the perturbation changed or
    not the original value.

    Args:
        *args: Constituent datasets, each with a unique name and matching
            number of samples"""

    def __init__(self, *args: NamedDataset) -> None:
        if len(args) > 1 and not all(
            len(args[0]) == len(dataset) for dataset in args[1:]
        ):
            raise ValueError("Size mismatch between datasets")
        self._list = sorted(args, key=operator.attrgetter("data_type"), reverse=True)
        self.datasets = {dataset.name: dataset for dataset in self._list}
        if len(self.datasets) != len(args):
            raise ValueError("One or more datasets have the same name")
        self._perturbation = None

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        indices = None
        items = [[dataset[index] for dataset in self.datasets.values()]]
        if self.perturbation is not None:
            values: list[torch.Tensor] = []
            for dataset in self._list:
                if dataset.name == self.perturbation.dataset_name:
                    left, middle, right = torch.tensor_split(
                        dataset[index], self.perturbation.feature_indices
                    )
                    if self.perturbation.is_relative:
                        # plus_std/minus_std: offset each sample's own value,
                        # rather than replacing it with a fixed target.
                        perturbed = middle + self.perturbation.mapped_value
                    else:
                        perturbed = self.perturbation.mapped_value
                    values.extend((left, perturbed, right))
                    original = dataset[index][self.perturbation.feature_slice]
                    changed = torch.any(original != perturbed)
                    # An all-zero one-hot vector means the original category
                    # was missing; skip these instead of treating the forced
                    # target value as a meaningful perturbation.
                    not_missing = torch.any(original != 0)
                    indices = changed & not_missing
                else:
                    values.append(dataset[index])
            items.append(values)
        out = tuple(torch.cat(item, dim=-1) for item in items)
        if indices is not None:
            out += (indices,)
        return out

    def __len__(self) -> int:
        return len(self._list[0])

    def __repr__(self) -> str:
        dataset_count = len(self._list)
        s = "s" if dataset_count != 1 else ""
        return f"{self.__class__.__name__}({dataset_count} dataset{s})"

    def _repr_html_(self) -> str:
        rows = ""
        for dataset in self._list:
            num_classes = (
                str(dataset.num_classes)
                if isinstance(dataset, DiscreteDataset)
                else "N/A"
            )
            rows += (
                "<tr><td style='text-align:left'>"
                + "</td><td style='text-align:center'>".join(
                    (
                        dataset.name,
                        dataset.data_type,
                        f"{dataset.num_feature_names:,}",
                        num_classes,
                    )
                )
                + "</td></tr>"
            )
        return f"""<table>
            <thead>
            <tr>
                <th colspan="4" style="text-align:center">
                    <abbr title="Multi-omics variational auto-encoders"
                    style="font-variant:small-caps; text-transform: lowercase">
                    MOVE</abbr> dataset ({len(self):,} samples)
                </th>
            </tr>
            <tr>
                <th style="text-align:center">data</th>
                <th style="text-align:center">type</th>
                <th style="text-align:center"># features</th>
                <th style="text-align:center"># classes</th>
            </tr>
            </thead>
            <tbody>{rows}</tbody>
        </table>"""

    @property
    def num_features(self) -> int:
        """Total number of (encoded) features across all constituent datasets."""
        return sum(dataset.num_features for dataset in self._list)

    @property
    def num_discrete_features(self) -> int:
        """Total number of (encoded) features across discrete datasets only."""
        return sum(
            dataset.num_features
            for dataset in self._list
            if isinstance(dataset, DiscreteDataset)
        )

    @property
    def num_continuous_features(self) -> int:
        """Total number of features across continuous datasets only."""
        return sum(
            dataset.num_features
            for dataset in self._list
            if isinstance(dataset, ContinuousDataset)
        )

    @property
    def discrete_datasets(self) -> list[DiscreteDataset]:
        """List of constituent discrete datasets."""
        return [
            dataset for dataset in self._list if isinstance(dataset, DiscreteDataset)
        ]

    @property
    def continuous_datasets(self) -> list[ContinuousDataset]:
        """List of constituent continuous datasets."""
        return [
            dataset for dataset in self._list if isinstance(dataset, ContinuousDataset)
        ]

    @property
    def discrete_shapes(self) -> list[tuple[int, int]]:
        """Original (unflattened) shape, i.e., ``(num_feature_names,
        num_classes)``, of each discrete dataset."""
        return [dataset.original_shape for dataset in self.discrete_datasets]

    @property
    def continuous_shapes(self) -> list[int]:
        """Number of features of each continuous dataset."""
        return [dataset.num_features for dataset in self.continuous_datasets]

    @property
    def dataset_names(self) -> list[str]:
        """Names of all constituent datasets."""
        return list(self.datasets.keys())

    @property
    def feature_names(self) -> list[str]:
        """Feature names across all constituent datasets, in concatenation
        order."""
        feature_names = []
        for dataset in self._list:
            if dataset.feature_names:
                feature_names.extend(dataset.feature_names)
            else:
                raise ValueError("Missing feature names in one or more datasets")
        return feature_names

    @property
    def discrete_feature_names(self) -> list[str]:
        """Feature names across discrete datasets only."""
        feature_names = []
        for dataset in self.discrete_datasets:
            feature_names.extend(dataset.feature_names)
        return feature_names

    @property
    def continuous_feature_names(self) -> list[str]:
        """Feature names across continuous datasets only."""
        feature_names = []
        for dataset in self.continuous_datasets:
            feature_names.extend(dataset.feature_names)
        return feature_names

    @property
    def perturbation(self) -> Optional["Perturbation"]:
        """Currently active perturbation, if any (see :meth:`perturb`)."""
        return self._perturbation

    @perturbation.setter
    def perturbation(self, value: Optional["Perturbation"]) -> None:
        if value is not None:
            if value.dataset_name not in self.datasets:
                raise KeyError(
                    f"Target dataset '{value.dataset_name}' not found in "
                    "MOVE dataset"
                )
            dataset = self.datasets[value.dataset_name]
            if value.feature_name not in dataset.feature_names:
                raise KeyError(
                    f"Target feature {value.feature_name} not found in "
                    f"'{dataset}' dataset"
                )
            if isinstance(dataset, DiscreteDataset):
                if value.perturbation_type != "value":
                    raise ValueError(
                        f"Perturbation type '{value.perturbation_type}' is only "
                        "supported for continuous datasets; discrete features "
                        "can only be set to a specific value."
                    )
                value.mapped_value = dataset.one_hot_encode(value.target_value)
            elif value.perturbation_type == "value":
                value.mapped_value = torch.FloatTensor([value.target_value])
            else:
                # minimum/maximum/plus_std/minus_std: derived from the
                # feature's own values, computed once and cached on the
                # Perturbation via mapped_value.
                feature_values = dataset.select(value.feature_name)
                if value.perturbation_type == "minimum":
                    value.mapped_value = feature_values.min(dim=0).values
                elif value.perturbation_type == "maximum":
                    value.mapped_value = feature_values.max(dim=0).values
                elif value.perturbation_type == "plus_std":
                    std = feature_values.std(dim=0)
                    if torch.isnan(std).any() or (std == 0).all():
                        logger.warning(
                            f"Feature '{value.feature_name}' in dataset "
                            f"'{value.dataset_name}' has too few valid observations "
                            "to compute a reliable standard deviation for "
                            "'plus_std' perturbation; result may be meaningless."
                        )
                    value.mapped_value = value.num_std * std
                elif value.perturbation_type == "minus_std":
                    std = feature_values.std(dim=0)
                    if torch.isnan(std).any() or (std == 0).all():
                        logger.warning(
                            f"Feature '{value.feature_name}' in dataset "
                            f"'{value.dataset_name}' has too few valid observations "
                            "to compute a reliable standard deviation for "
                            "'minus_std' perturbation; result may be meaningless."
                        )
                    value.mapped_value = -value.num_std * std
                else:
                    raise ValueError(
                        f"Unknown perturbation_type: {value.perturbation_type!r}. "
                        "Expected one of 'value', 'minimum', 'maximum', "
                        "'plus_std', 'minus_std'."
                    )
            value.feature_slice = dataset.feature_slice(value.feature_name)
        self._perturbation = value

    @classmethod
    def load(
        cls,
        path: Path,
        discrete_dataset_names: list[str],
        continuous_dataset_names: list[str],
        split: Split = "all",
    ) -> "MoveDataset":
        """Load dataset.

        Args:
            path: Path to encoded data
            discrete_dataset_names: Names of discrete datasets
            continuous_dataset_names: Names of continuous datasets
            split: Subset of data to load ('train', 'test', 'valid', or 'all')
        """
        if split != "all":
            ind_dict: IndicesDict = torch.load(
                path / EncodeData.indices_filename, weights_only=False
            )
            indices = ind_dict.get(f"{split}_indices")
            if indices is None:
                raise KeyError(f"Unknown data subset: '{split}'")
        else:
            indices = None
        datasets: list[NamedDataset] = []
        for dataset_name in discrete_dataset_names:
            dataset = DiscreteDataset.load(path / f"{dataset_name}.pt", indices)
            datasets.append(dataset)
        for dataset_name in continuous_dataset_names:
            dataset = ContinuousDataset.load(path / f"{dataset_name}.pt", indices)
            datasets.append(dataset)
        return cls(*datasets)

    def feature_names_of(self, dataset_name: str) -> list[str]:
        """Return feature names of a constituent dataset."""
        return self.datasets[dataset_name].feature_names

    def find(self, feature_name) -> NamedDataset:
        """Return constituent dataset which contains feature name."""
        for dataset in self._list:
            if feature_name in dataset.feature_names:
                return dataset
        raise KeyError(f"{feature_name} not found in any dataset")

    def perturb(
        self,
        dataset_name: str,
        feature_name: str,
        value: Union[str, float, None],
        perturbation_type: PerturbationType = "value",
        num_std: float = 1.0,
    ) -> None:
        """Add a perturbation to a feature in a constituent dataset.

        Args:
            dataset_name: Name of dataset to perturb
            feature_name: Name of feature in dataset to perturb
            value: Value of perturbation (used only when
                ``perturbation_type`` is ``"value"``; ignored otherwise)
            perturbation_type: How to perturb the feature. ``"value"``
                (default) replaces it with ``value``. ``"minimum"``/
                ``"maximum"``/``"plus_std"``/``"minus_std"`` are
                continuous-only, and compute the replacement/offset from the
                feature's own values instead of taking ``value``.
            num_std: Number of standard deviations added/subtracted by
                ``"plus_std"``/``"minus_std"`` (default 1)
        """
        self.perturbation = Perturbation(
            dataset_name, feature_name, value, perturbation_type, num_std
        )

    def remove_perturbation(self) -> None:
        """Remove perturbation from dataset."""
        self.perturbation = None

    def select(self, feature_name: str) -> torch.Tensor:
        """Slice and return values corresponding to a single feature. If the
        same feature name exists in more than one dataset, the first matching
        feature will be returned."""
        for dataset in self._list:
            if feature_name in dataset.feature_names:
                return dataset.select(feature_name)
        raise KeyError(f"{feature_name} not found in any dataset")


class Perturbation:
    """Perturbation in a MOVE dataset. A perturbation will target a feature in
    one of the MOVE datasets. By default (``perturbation_type="value"``), all
    the values of that feature will be replaced by the defined target value.
    For example, target 'metformin' feature in 'drugs' dataset and change
    value from 0 to 1. For continuous features, ``perturbation_type`` can
    instead derive the change from the feature's own values (see
    :data:`PerturbationType`).

    Args:
        target_dataset_name: Name of dataset containing the target feature
        target_feature_name: Name of feature to perturb
        target_value: Value the feature will be replaced with (only used
            when ``perturbation_type`` is ``"value"``)
        perturbation_type: How to perturb the feature; see
            :data:`PerturbationType`
        num_std: Number of standard deviations added/subtracted by
            ``"plus_std"``/``"minus_std"`` (default 1)"""

    def __init__(
        self,
        target_dataset_name: str,
        target_feature_name: str,
        target_value: Union[str, float, None],
        perturbation_type: PerturbationType = "value",
        num_std: float = 1.0,
    ) -> None:
        if num_std <= 0:
            raise ValueError("Number of standard deviations must be positive")
        self.dataset_name = target_dataset_name
        self.feature_name = target_feature_name
        self.target_value = target_value
        self.perturbation_type = perturbation_type
        self.num_std = num_std

    def __repr__(self) -> str:
        return str(self)

    @property
    def is_relative(self) -> bool:
        """Whether this perturbation offsets each sample's own value (True,
        for ``"plus_std"``/``"minus_std"``) rather than replacing it with a
        fixed value (False, for ``"value"``/``"minimum"``/``"maximum"``)."""
        return self.perturbation_type in RELATIVE_PERTURBATION_TYPES

    def __str__(self) -> str:
        return f'{self.__class__.__name__}("{self.dataset_name}/{self.feature_name}")'

    @property
    def feature_indices(self) -> tuple[int, int]:
        """Start/stop column indices of the target feature, as a tuple."""
        slice_ = self.feature_slice
        return slice_.start, slice_.stop

    @property
    def feature_slice(self) -> slice:
        """Slice selecting the target feature's columns in its dataset's
        tensor. Set automatically once the perturbation is assigned to a
        :class:`MoveDataset`."""
        if (slice_ := getattr(self, "_feature_slice", None)) is None:
            raise UnsetProperty("Target feature indices")
        return slice_

    @feature_slice.setter
    def feature_slice(self, value: slice) -> None:
        self._feature_slice = value

    @property
    def mapped_value(self) -> torch.Tensor:
        """Target value, encoded to match the target feature's representation
        (one-hot for discrete features, a 1-element tensor for continuous
        ones). Set automatically once the perturbation is assigned to a
        :class:`MoveDataset`."""
        if (value := getattr(self, "_mapped_value", None)) is None:
            raise UnsetProperty("Encoded target value")
        return value

    @mapped_value.setter
    def mapped_value(self, mapped_value: torch.Tensor) -> None:
        self._mapped_value = mapped_value
