from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
import torch
import xarray as xr
from loguru import logger as lgr_logger
from omegaconf import OmegaConf
from torch.utils.data import Dataset
from torchvision import transforms  # pyright: ignore[reportMissingTypeStubs]
from torchvision.io import read_image  # pyright: ignore[reportMissingTypeStubs]

from ordinal_cqr.datasets.surya_zarr import (
    discover_surya_year_groups,
    open_surya_year_dataset,
    timestamps_in_surya_year_partition,
    unambiguous_surya_timestamps,
)

if TYPE_CHECKING:
    class _HelioNetCDFBase:
        def __init__(self, **kwargs: Any) -> None: ...
        def filter_valid_indices(self) -> list[Any]: ...
else:
    try:
        from terratorch_surya.datasets.helio import (  # type: ignore[import-not-found]
            HelioNetCDFDataset as _HelioNetCDFBase,
        )
    except ImportError:
        _HelioNetCDFBase = object


def _read_csv_df(path: str | Path) -> pd.DataFrame:
    """Read a CSV file into a pandas DataFrame."""
    return cast(pd.DataFrame, cast(Any, pd).read_csv(path))


def _index_by_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the ``timestamp`` column into a sorted DatetimeIndex."""
    indexed = df.copy()
    indexed["timestamp"] = pd.DatetimeIndex(indexed["timestamp"])
    return cast(pd.DataFrame, cast(Any, indexed).set_index("timestamp").sort_index())


def filter_ocqr_flare_rows(
    flare_index: pd.DataFrame,
    *,
    ordinal_label_column: str = "max_goes_class",
    numeric_target_column: str = "max_intensity",
    fq_max_intensity: float | None = None,
    excluded_goes_classes: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Apply a prespecified retained-population rule to a flare index.

    The canonical raw-flux OCQR variant excludes FQ horizons whose background
    flux reaches the B-class threshold and known label/flux inconsistencies.
    Filtering occurs before timestamp availability filtering so every split
    follows the same declared population rule.
    """
    exclusion_masks = ocqr_flare_row_exclusion_masks(
        flare_index,
        ordinal_label_column=ordinal_label_column,
        numeric_target_column=numeric_target_column,
        fq_max_intensity=fq_max_intensity,
        excluded_goes_classes=excluded_goes_classes,
    )
    excluded = pd.Series(False, index=flare_index.index, dtype=bool)
    for mask in exclusion_masks.values():
        excluded |= mask
    return cast(pd.DataFrame, cast(Any, flare_index.loc[~excluded]).copy())


def ocqr_flare_row_exclusion_masks(
    flare_index: pd.DataFrame,
    *,
    ordinal_label_column: str = "max_goes_class",
    numeric_target_column: str = "max_intensity",
    fq_max_intensity: float | None = None,
    excluded_goes_classes: tuple[str, ...] = (),
) -> dict[str, pd.Series]:
    """Return named, non-mutating exclusion masks for the OCQR solar policy."""
    required_columns = {ordinal_label_column}
    if fq_max_intensity is not None:
        required_columns.add(numeric_target_column)
    missing_columns = required_columns.difference(flare_index.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Flare index is missing required columns: {missing}.")

    raw_labels = cast(Any, flare_index[ordinal_label_column]).astype("string")
    labels = cast(pd.Series, raw_labels.str.strip().str.upper())
    masks: dict[str, pd.Series] = {}
    if fq_max_intensity is not None:
        numeric_series = cast(
            pd.Series,
            cast(Any, pd).to_numeric(flare_index[numeric_target_column], errors="coerce"),
        )
        numeric_values = cast(np.ndarray[Any, Any], cast(Any, numeric_series).to_numpy(dtype=np.float64))
        invalid_fq_target = (labels == "FQ") & ~np.isfinite(numeric_values)
        if bool(np.asarray(invalid_fq_target, dtype=bool).any()):
            raise ValueError(
                "FQ rows must have finite numeric targets when applying the "
                "OCQR retained-population rule."
            )
        masks["fq_intensity_at_or_above_threshold"] = (
            (labels == "FQ") & (numeric_values >= fq_max_intensity)
        )
    if excluded_goes_classes:
        excluded = {str(label).strip().upper() for label in excluded_goes_classes}
        masks["excluded_goes_class"] = cast(pd.Series, cast(Any, labels).isin(excluded))
    return masks


def build_ocqr_flare_manifest_audit(
    flare_index_path: str,
    *,
    split_name: str,
    ordinal_label_column: str = "max_goes_class",
    numeric_target_column: str = "max_intensity",
    fq_max_intensity: float | None = None,
    excluded_goes_classes: tuple[str, ...] = (),
) -> dict[str, object]:
    """Build reproducible source and retained-manifest provenance for one split."""
    source_path = Path(flare_index_path)
    raw = _read_csv_df(source_path)
    masks = ocqr_flare_row_exclusion_masks(
        raw,
        ordinal_label_column=ordinal_label_column,
        numeric_target_column=numeric_target_column,
        fq_max_intensity=fq_max_intensity,
        excluded_goes_classes=excluded_goes_classes,
    )
    excluded = pd.Series(False, index=raw.index, dtype=bool)
    for mask in masks.values():
        excluded |= mask
    retained = cast(pd.DataFrame, cast(Any, raw.loc[~excluded]).copy())
    labels = [_map_goes_class(val) for val in cast(list[object], cast(Any, retained[ordinal_label_column]).tolist())]
    retained_csv = str(cast(Any, retained).to_csv(index=False, lineterminator="\n")).encode("utf-8")
    return {
        "split": split_name,
        "source_index": {
            "path": str(source_path),
            "sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "row_count": len(raw),
        },
        "retained_manifest": {
            "sha256": hashlib.sha256(retained_csv).hexdigest(),
            "row_count": len(retained),
            "hash_representation": "UTF-8 CSV after policy filtering; source row order and columns preserved",
            "class_counts": {
                str(class_id): sum(label == class_id for label in labels)
                for class_id in range(5)
            },
        },
        "exclusions": {
            "total": int(np.asarray(excluded, dtype=bool).sum()),
            "by_reason": {
                reason: int(np.asarray(mask, dtype=bool).sum())
                for reason, mask in masks.items()
            },
        },
    }


def _map_goes_class(value: object) -> int:
    """Map a supplied GOES/FQ class value to the canonical ordinal index."""
    if value is None or bool(cast(Any, pd).isna(value)):
        raise ValueError("GOES class label must not be missing.")
    normalized_value = str(value).strip().upper()
    if normalized_value == "FQ":
        return 0
    mapping = {"A": 0, "B": 1, "C": 2, "M": 3, "X": 4}
    class_name = normalized_value[0]
    if class_name not in mapping:
        raise ValueError(f"Unknown GOES class label: {value!r}.")
    return mapping[class_name]


class FlareHelioviewerRegDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]):
    """Dataset for solar flare regression using Helioviewer images."""

    valid_timestamps: list[pd.Timestamp]
    augment: transforms.Compose | None

    def __init__(
        self,
        input_index_path: str,
        input_time_delta: list[int],
        input_stat_path: str,
        flare_index_path: str,
        limb_mask_path: str,
        scaler_mul: float,
        scaler_shift: float,
        scaler_div: float,
        label_type: str,
        target_norm_type: str,
        phase: str,
        ordinal_label_type: str = "max_goes_class",
    ) -> None:
        super().__init__()
        self.input_time_delta = input_time_delta
        self.stats: Any = OmegaConf.load(input_stat_path)
        self.limb_mask: np.ndarray[Any, Any] = cast(np.ndarray[Any, Any], np.load(limb_mask_path))
        self.scaler_mul = scaler_mul
        self.scaler_shift = scaler_shift
        self.scaler_div = scaler_div
        self.label_type = label_type
        self.target_norm_type = target_norm_type
        self.phase = phase
        self.ordinal_label_type = ordinal_label_type

        self.index = _index_by_timestamp(_read_csv_df(input_index_path))
        self.flare_index = _index_by_timestamp(_read_csv_df(flare_index_path))

        self._get_valid_indices()
        lgr_logger.info(f"{self.phase} instances: {len(self)}")

        if self.phase == "train":
            self.augment = transforms.Compose(  # pyright: ignore[reportUnknownMemberType]
                [
                    transforms.RandomRotation(degrees=11),  # pyright: ignore[reportUnknownMemberType]
                    transforms.RandomHorizontalFlip(p=0.5),  # pyright: ignore[reportUnknownMemberType]
                    transforms.RandomVerticalFlip(p=0.5),  # pyright: ignore[reportUnknownMemberType]
                ]
            )
        else:
            self.augment = None

    def __len__(self) -> int:
        """Return the number of valid timestamps."""
        return len(self.valid_timestamps)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Return ``(X, Z, Y_ord, timestamp)`` for one Helioviewer sequence."""
        current_time = self.valid_timestamps[idx]
        required_times = [
            cast(pd.Timestamp, current_time + pd.Timedelta(minutes=dt))
            for dt in self.input_time_delta
        ]

        images: list[torch.Tensor] = []
        for t in required_times:
            img_path = str(cast(Any, self.index).loc[t, "input"])
            img = read_image(img_path)
            images.append(self.transform(img))

        x = torch.stack(images, dim=1).float()
        raw_target: Any = cast(Any, self.flare_index).loc[current_time, self.label_type]
        target = self.transform_target(raw_target)
        raw_ord: Any = cast(Any, self.flare_index).loc[current_time, self.ordinal_label_type]
        ordinal_label = _map_goes_class(raw_ord)
        return (
            x,
            torch.tensor(target, dtype=torch.float32),
            torch.tensor(ordinal_label, dtype=torch.long),
            int(current_time.value),
        )

    def _get_valid_indices(self) -> None:
        time_deltas = pd.to_timedelta(self.input_time_delta, unit="min")
        idx = cast(pd.DatetimeIndex, self.index.index)

        valid_mask = np.ones(len(idx), dtype=bool)
        for dt in time_deltas:
            required_times = idx + dt
            has_required_time = np.asarray(required_times.isin(idx), dtype=bool)
            valid_mask = valid_mask & has_required_time

        valid_sequence_timestamps = idx[valid_mask]
        flare_idx = cast(pd.DatetimeIndex, self.flare_index.index)
        final_valid_timestamps = cast(
            pd.DatetimeIndex,
            cast(Any, valid_sequence_timestamps).intersection(flare_idx),
        )
        self.valid_timestamps = sorted(
            cast(list[pd.Timestamp], final_valid_timestamps.tolist())
        )

    def transform(self, data: torch.Tensor) -> torch.Tensor:
        """Apply augmentations, limb masking, and scaling to an input image tensor."""
        data = data.float()
        if hasattr(self, "augment") and self.augment is not None:
            data = cast(torch.Tensor, self.augment(data))

        limb_mask = torch.as_tensor(self.limb_mask, dtype=data.dtype, device=data.device)
        data = data * limb_mask + 127.5 * (1.0 - limb_mask)
        scaled = data * self.scaler_mul
        shift = scaled + self.scaler_shift
        return shift / self.scaler_div

    def transform_target(self, target: Any) -> float:
        """Apply normalization to the regression target label."""
        match self.target_norm_type:
            case "log":
                numeric = float(target)
                if numeric == 0.0:
                    lgr_logger.warning("target is zero?")
                return float(np.log10(numeric) + 9.0)
            case _:
                raise ValueError(
                    f"Unknown target_norm_type: '{self.target_norm_type}'. Expected 'log'."
                )


class FlareSuryaBenchDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]):
    """Dataset for solar flare regression/classification using surya-bench data."""

    valid_timestamps: list[pd.Timestamp]

    def __init__(
        self,
        input_zarr_path: str,
        input_time_delta: list[int],
        input_stat_path: str,
        flare_index_path: str,
        limb_mask_path: str,
        label_type: str,
        target_norm_type: str,
        phase: str,
        channel: str = "hmi_m",
        channels: list[str] | None = None,
        expected_channels: int | None = None,
        expected_image_size: list[int] | tuple[int, int] | None = None,
        require_per_channel_stats: bool = False,
        apply_limb_mask: bool = False,
        limb_mask_channels: list[str] | None = None,
        limb_mask_channel_prefixes: list[str] | None = None,
        ordinal_label_type: str = "max_goes_class",
        filter_numeric_target_column: str = "max_intensity",
        fq_max_intensity: float | None = None,
        excluded_goes_classes: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        self.channels = list(channels) if channels is not None else None
        self.channel = channel
        self.expected_channels = expected_channels
        self.expected_image_size = (
            tuple(expected_image_size) if expected_image_size is not None else None
        )
        self.require_per_channel_stats = require_per_channel_stats
        self.apply_limb_mask = apply_limb_mask
        self.limb_mask_channels = {
            str(ch).lower() for ch in (limb_mask_channels or [])
        }
        self.limb_mask_channel_prefixes = tuple(
            str(prefix).lower() for prefix in (limb_mask_channel_prefixes or [])
        )

        self.years = discover_surya_year_groups(input_zarr_path)

        self._arrays: dict[str, xr.DataArray] = {}
        for year in self.years:
            ds = cast(xr.Dataset, open_surya_year_dataset(input_zarr_path, year))
            stacked_name = next(
                (name for name, value in ds.data_vars.items() if "channel" in value.dims),
                None,
            )
            if stacked_name is not None:
                da: Any = ds[stacked_name]
                if "channel_names" in da.attrs:
                    da = da.assign_coords(channel=da.attrs["channel_names"])

                available_channels = [str(value) for value in da.coords["channel"].to_numpy()]
                if self.channels is None:
                    self.channels = available_channels
                    lgr_logger.info(
                        f"Auto-selected Zarr channels in stored order: {self.channels}"
                    )
                selected_channels = self.channels
                missing_channels = set(selected_channels).difference(available_channels)
                if missing_channels:
                    raise ValueError(
                        f"Zarr group {year} is missing requested channels: "
                        f"{sorted(missing_channels)}. Available: {available_channels}."
                    )
                da = da.sel(channel=selected_channels)
                if "time" in da.dims:
                    da = da.rename({"time": "timestep"})
                self._arrays[year] = cast(xr.DataArray, da)
            else:
                if self.channels is None:
                    self.channels = [str(k) for k in ds.data_vars]
                    lgr_logger.info(
                        f"Auto-selected Zarr variables in stored order: {self.channels}"
                    )
                selected_channels = self.channels
                missing_channels = set(selected_channels).difference(
                    str(k) for k in ds.data_vars
                )
                if missing_channels:
                    raise ValueError(
                        f"Zarr group {year} is missing requested channels: "
                        f"{sorted(missing_channels)}."
                    )
                self._arrays[year] = xr.concat(
                    [ds[name] for name in selected_channels],
                    dim=pd.Index(selected_channels, name="channel"),
                )

        first_array = next(iter(self._arrays.values()))
        channel_count = int(first_array.sizes.get("channel", 1))
        if self.expected_channels is not None and channel_count != self.expected_channels:
            raise ValueError(
                f"Expected {self.expected_channels} input channels, found {channel_count}."
            )
        spatial_shape = tuple(int(dim) for dim in first_array.shape[-2:])
        if self.expected_image_size is not None and spatial_shape != self.expected_image_size:
            raise ValueError(
                f"Expected image size {self.expected_image_size}, found {spatial_shape}."
            )

        index_timestamps: list[pd.DatetimeIndex] = []
        for year, da in self._arrays.items():
            da_any: Any = da
            if "timestep" in da_any.coords:
                timestamps = pd.DatetimeIndex(da_any.coords["timestep"].to_numpy())
                partition_timestamps = timestamps_in_surya_year_partition(
                    timestamps, year
                )
                mismatched_year_count = len(timestamps) - len(partition_timestamps)
                if mismatched_year_count:
                    lgr_logger.warning(
                        f"{phase}: excluded {mismatched_year_count} Zarr frames "
                        f"stored outside calendar-year partition {year}."
                    )
                index_timestamps.append(partition_timestamps)
            else:
                lgr_logger.warning("No 'timestep' coordinates found in Zarr store!")
                index_timestamps.append(pd.DatetimeIndex(range(len(da))))

        all_timestamps = pd.DatetimeIndex(np.concatenate(index_timestamps))
        self.index_timestamps = unambiguous_surya_timestamps(all_timestamps)
        ambiguous_count = len(all_timestamps) - len(self.index_timestamps)
        if ambiguous_count:
            lgr_logger.warning(
                f"{phase}: excluded {ambiguous_count} Zarr frames at "
                "non-unique timestamps."
            )

        self.input_time_delta = input_time_delta
        self.stats: Any = OmegaConf.load(input_stat_path)
        self.limb_mask: np.ndarray[Any, Any] = cast(np.ndarray[Any, Any], np.load(limb_mask_path))
        if self.limb_mask.shape != spatial_shape:
            raise ValueError(
                f"Limb mask shape {self.limb_mask.shape} does not match image size "
                f"{spatial_shape}."
            )
        assert self.channels is not None
        self._mask_channel_flags = np.asarray(
            [
                self.apply_limb_mask
                or ch.lower() in self.limb_mask_channels
                or ch.lower().startswith(self.limb_mask_channel_prefixes)
                for ch in self.channels
            ],
            dtype=bool,
        )
        if (
            not self.apply_limb_mask
            and (self.limb_mask_channels or self.limb_mask_channel_prefixes)
            and not bool(self._mask_channel_flags.any())
        ):
            raise ValueError(
                "The configured selective limb-mask policy did not match any "
                f"input channels: {self.channels}."
            )

        self.label_type = label_type
        self.target_norm_type = target_norm_type
        self.phase = phase
        self.ordinal_label_type = ordinal_label_type

        raw_flare_index = _read_csv_df(flare_index_path)
        filtered = filter_ocqr_flare_rows(
            raw_flare_index,
            ordinal_label_column=ordinal_label_type,
            numeric_target_column=filter_numeric_target_column,
            fq_max_intensity=fq_max_intensity,
            excluded_goes_classes=excluded_goes_classes,
        )
        excluded_count = len(raw_flare_index) - len(filtered)
        if excluded_count:
            lgr_logger.info(
                f"{self.phase}: excluded {excluded_count} rows using the "
                "configured OCQR retained-population rule."
            )
        self.flare_index = _index_by_timestamp(filtered)

        self._get_valid_indices()
        lgr_logger.info(f"{self.phase} instances: {len(self)}")

    def get_by_timestamp(self, timestamp: str | pd.Timestamp) -> np.ndarray[Any, Any]:
        """Fetch a single HMI image by its exact timestamp."""
        ts = pd.Timestamp(timestamp)
        if bool(cast(Any, pd).isna(ts)):
            raise ValueError(f"Invalid timestamp: {timestamp!r}")
        assert isinstance(ts, pd.Timestamp)
        year = str(ts.year)
        if year not in self._arrays:
            raise KeyError(f"Year {year} not loaded in this dataset.")
        image = cast(xr.DataArray, cast(Any, self._arrays[year]).sel(timestep=ts))
        return self._canonicalize_frame(image, timestamp=ts)

    @staticmethod
    def _canonicalize_frame(
        image: xr.DataArray, *, timestamp: pd.Timestamp
    ) -> np.ndarray[Any, Any]:
        """Return one selected Surya frame in ``(channel, height, width)`` order."""
        for time_dim in ("timestep", "time"):
            if time_dim not in image.dims:
                continue
            count = int(image.sizes[time_dim])
            if count != 1:
                raise ValueError(
                    f"Expected exactly one Surya frame at {timestamp}, found "
                    f"{count} along {time_dim!r}."
                )
            image = image.isel({time_dim: 0}, drop=True)

        if "channel" not in image.dims:
            raise ValueError(
                f"Surya frame at {timestamp} has no channel dimension: {image.dims}."
            )
        spatial_dims = [str(dim) for dim in image.dims if dim != "channel"]
        if len(spatial_dims) != 2:
            raise ValueError(
                f"Expected two spatial dimensions for Surya frame at {timestamp}, "
                f"found {spatial_dims}."
            )
        return np.asarray(
            image.transpose("channel", *spatial_dims).to_numpy(), dtype=np.float32
        )

    def __len__(self) -> int:
        """Return the number of valid samples in the dataset."""
        return len(self.valid_timestamps)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Return ``(X, Z, Y_ord, timestamp)`` for one Surya sequence."""
        current_time = self.valid_timestamps[idx]
        required_times = [
            cast(pd.Timestamp, current_time + pd.Timedelta(minutes=dt))
            for dt in self.input_time_delta
        ]

        images: list[torch.Tensor] = []
        for t in required_times:
            img = self.get_by_timestamp(t)
            images.append(self.transform(img))

        x = torch.stack(images, dim=1).float()
        raw_target = cast(float | str, self.flare_index.loc[current_time, self.label_type])
        target = self.transform_target(raw_target)

        dtype = (
            torch.long
            if self.target_norm_type in ("binary", "multi_class")
            else torch.float32
        )
        if self.target_norm_type in ("binary", "multi_class"):
            ordinal_label = int(target)
        else:
            raw_ord_surya: Any = cast(Any, self.flare_index).loc[current_time, self.ordinal_label_type]
            ordinal_label = _map_goes_class(raw_ord_surya)
        return (
            x,
            torch.tensor(target, dtype=dtype),
            torch.tensor(ordinal_label, dtype=torch.long),
            int(current_time.value),
        )

    def _get_valid_indices(self) -> None:
        """Build ``self.valid_timestamps`` from available frames and flare labels."""
        time_deltas = pd.to_timedelta(self.input_time_delta, unit="min")
        idx = self.index_timestamps

        valid_mask = np.ones(len(idx), dtype=bool)
        for dt in time_deltas:
            required_times = idx + dt
            has_required_time = np.asarray(required_times.isin(idx), dtype=bool)
            valid_mask = valid_mask & has_required_time

        valid_sequence_timestamps = idx[valid_mask]
        flare_idx = cast(pd.DatetimeIndex, self.flare_index.index)
        final_valid_timestamps = cast(
            pd.DatetimeIndex,
            cast(Any, valid_sequence_timestamps).intersection(flare_idx),
        )
        self.valid_timestamps = sorted(
            cast(list[pd.Timestamp], final_valid_timestamps.tolist())
        )

    def transform(self, arr: np.ndarray[Any, Any]) -> torch.Tensor:
        """Apply signed log1p transform and standardization to an input image."""
        arr_transformed = np.sign(arr) * np.log1p(np.abs(arr))
        mean = np.asarray(self.stats.mean, dtype=np.float32)
        std = np.asarray(self.stats.std, dtype=np.float32)
        if self.require_per_channel_stats and (mean.ndim != 1 or std.ndim != 1):
            raise ValueError(
                "This configuration requires one mean and std per input channel."
            )
        if mean.ndim == 1:
            mean = mean[:, np.newaxis, np.newaxis]
        if std.ndim == 1:
            std = std[:, np.newaxis, np.newaxis]
        if mean.size not in (1, arr.shape[0]) or std.size not in (1, arr.shape[0]):
            raise ValueError(
                "Statistics must be scalar or have one mean/std per input channel; "
                f"got mean shape {mean.shape}, std shape {std.shape}, and "
                f"{arr.shape[0]} channels."
            )
        if (
            not bool(np.all(np.isfinite(mean)))
            or not bool(np.all(np.isfinite(std)))
            or bool(np.any(std <= 0))
        ):
            raise ValueError("Input statistics must be finite and have positive standard deviations.")
        arr_normalized = (arr_transformed - mean) / std
        if bool(self._mask_channel_flags.any()):
            channel_masks = np.where(
                self._mask_channel_flags[:, np.newaxis, np.newaxis],
                self.limb_mask[np.newaxis, :, :],
                1.0,
            )
            arr_normalized = arr_normalized * channel_masks
        return torch.as_tensor(np.asarray(arr_normalized, dtype=np.float32))

    def transform_target(self, target: float | str) -> float | int:
        """Apply normalization to the target label."""
        match self.target_norm_type:
            case "log":
                numeric = float(target)
                if numeric == 0.0:
                    raise ValueError(
                        f"target is zero at — log10(0) is undefined. "
                        f"Check your flare_index for label_type='{self.label_type}'."
                    )
                return float(np.log10(numeric) + 9.0)
            case "binary":
                return int(target)
            case "multi_class":
                if bool(cast(Any, pd).isna(target)) or target == "FQ":
                    return 0
                return _map_goes_class(str(target).upper())
            case _:
                raise ValueError(
                    f"Unknown target_norm_type: '{self.target_norm_type}'. "
                    "Expected 'log', 'binary', or 'multi_class'."
                )


class FlareSuryaClsDataset(_HelioNetCDFBase):
    """Dataset for solar flare classification using Surya/SDO data."""

    def __init__(
        self,
        sdo_data_root_path: str,
        index_path: str,
        flare_index_path: str,
        time_delta_input_minutes: list[int],
        time_delta_target_minutes: int,
        n_input_timestamps: int,
        rollout_steps: int,
        scalers: Any = None,
        num_mask_aia_channels: int = 0,
        drop_hmi_probability: float = 0.0,
        use_latitude_in_learned_flow: bool = False,
        channels: list[str] | None = None,
        phase: str = "train",
        pooling: int | None = None,
        random_vert_flip: bool = False,
    ) -> None:
        self.flare_index = _index_by_timestamp(_read_csv_df(flare_index_path))

        super().__init__(
            sdo_data_root_path=sdo_data_root_path,
            index_path=index_path,
            time_delta_input_minutes=time_delta_input_minutes,
            time_delta_target_minutes=time_delta_target_minutes,
            n_input_timestamps=n_input_timestamps,
            rollout_steps=rollout_steps,
            scalers=scalers,
            num_mask_aia_channels=num_mask_aia_channels,
            drop_hmi_probability=drop_hmi_probability,
            use_latitude_in_learned_flow=use_latitude_in_learned_flow,
            channels=channels,
            phase=phase,
            pooling=pooling,
            random_vert_flip=random_vert_flip,
        )

        self.valid_indices = self.filter_valid_indices()
        self.adjusted_length = len(self.valid_indices)

    def filter_valid_indices(self) -> list[Any]:
        """Filter timestamps to include only those present in the flare index."""
        valid_indices = super().filter_valid_indices()
        return [t for t in valid_indices if t in self.flare_index.index]

    def __len__(self) -> int:
        """Return the adjusted length of the dataset."""
        return self.adjusted_length
