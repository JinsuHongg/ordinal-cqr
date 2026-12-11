from pathlib import Path
from typing import Any, cast, overload

import cv2  # pyright: ignore[reportMissingImports]
import dask.array as da
import hydra
import numpy as np
import xarray as xr  # pyright: ignore[reportMissingImports]
import yaml
from dask.diagnostics.progress import ProgressBar
from loguru import logger as lgr_logger
from numpy.typing import NDArray
from omegaconf import DictConfig


@overload
def signumlog_transform(arr: da.Array) -> da.Array: ...


@overload
def signumlog_transform(arr: NDArray[Any]) -> NDArray[Any]: ...


def signumlog_transform(arr: da.Array | NDArray[Any]) -> da.Array | NDArray[Any]:
    """
    Applies the signed logarithmic (signumlog) transformation to a dask or numpy array.

    Preserves the sign of the input while compressing the magnitude logarithmically.
    Useful for solar magnetogram data where values span a wide dynamic range
    with both positive (north) and negative (south) polarities.

    Formula:
        signumlog(x) = sign(x) * log1p(|x|)

    Args:
        arr (da.Array | np.ndarray): Input array of any shape, float32 recommended.

    Returns:
        da.Array | np.ndarray: Transformed array, same shape and type as input.
    """
    if isinstance(arr, da.Array):
        da_mod = cast(Any, da)
        return cast(da.Array, da_mod.sign(arr) * da_mod.log1p(da_mod.fabs(arr)))
    return np.sign(arr) * np.log1p(np.abs(arr))


def create_solar_limb_mask(
    image_path: str | Path, threshold_value: int = 10
) -> tuple[NDArray[Any], NDArray[Any], tuple[int, int], int]:
    """
    Creates a binary mask for the solar disk from a Helioviewer JPEG/PNG.
    """
    cv2_mod = cast(Any, cv2)
    img = cast(
        NDArray[Any] | None, cv2_mod.imread(str(image_path), cv2_mod.IMREAD_GRAYSCALE)
    )

    if img is None:
        raise ValueError("Could not load image. Check the path.")

    _, binary_map = cv2_mod.threshold(img, threshold_value, 255, cv2_mod.THRESH_BINARY)
    contours, _ = cv2_mod.findContours(
        binary_map, cv2_mod.RETR_EXTERNAL, cv2_mod.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        lgr_logger.warning("No contours found. Returning empty mask.")
        return np.zeros_like(img), img, (0, 0), 0

    solar_disk_contour = max(contours, key=cv2_mod.contourArea)
    (x, y), radius_f = cv2_mod.minEnclosingCircle(solar_disk_contour)
    center = (int(x), int(y))
    radius = int(radius_f)

    mask: NDArray[Any] = np.zeros_like(img)
    cv2_mod.circle(mask, center, radius, 255, thickness=-1)
    mask = mask // 255

    np.save(Path("../../data/limb_mask.npy"), mask)
    return mask, img, center, radius


def build_dask_stack_from_zarr(
    zarr_path: str | Path,
    years: list[int] | None = None,
    threshold_value: int = 10,
    limb_mask_path: str | Path = "",
) -> tuple[da.Array, NDArray[Any]]:
    """
    Opens each year group from the zarr store, concatenates hmi_m along timestep,
    and creates a solar limb mask from the first valid image.

    Args:
        zarr_path (str | Path): Path to the root zarr store.
        years (list[int] | None): Years to load. Defaults to 2010–2024.
        threshold_value (int): Threshold for solar limb mask creation.

    Returns:
        full_stack (da.Array): shape (total_timesteps, 512, 512), dtype float32
        mask (np.ndarray): shape (H, W), values 0 or 1
    """
    _ = threshold_value
    if years is None:
        years = list(range(2010, 2025))

    cv2_mod = cast(Any, cv2)
    da_mod = cast(Any, da)
    xr_mod = cast(Any, xr)

    resolved_zarr_path = Path(zarr_path)
    arrays: list[da.Array] = []
    mask: NDArray[Any] | None = (
        cast(NDArray[Any], np.load(limb_mask_path))
        if limb_mask_path and Path(limb_mask_path).exists()
        else None
    )

    for year in years:
        group_path = resolved_zarr_path / str(year)
        if not group_path.exists():
            lgr_logger.warning(f"Year group not found, skipping: {group_path}")
            continue

        lgr_logger.info(f"Opening year: {year}")
        ds = xr_mod.open_zarr(resolved_zarr_path, group=str(year), chunks="auto")

        if mask is None:
            lgr_logger.info(f"Creating limb mask from first image of year {year}...")
            first_image = cast(NDArray[Any], ds["hmi_m"].isel(timestep=0).values)

            img_abs = np.abs(first_image)
            img_uint8 = (img_abs / np.nanmax(img_abs) * 255).astype(np.uint8)

            _, binary_map = cv2_mod.threshold(
                img_uint8, 0, 255, cv2_mod.THRESH_BINARY + cv2_mod.THRESH_OTSU
            )

            contours, _ = cv2_mod.findContours(
                binary_map, cv2_mod.RETR_EXTERNAL, cv2_mod.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                raise RuntimeError(
                    "No contours found when creating limb mask. Try adjusting threshold_value."
                )

            solar_disk_contour = max(contours, key=cv2_mod.contourArea)
            (x, y), radius_f = cv2_mod.minEnclosingCircle(solar_disk_contour)
            center = (int(x), int(y))
            radius = int(radius_f)

            mask = np.zeros(first_image.shape, dtype=np.uint8)
            cv2_mod.circle(mask, center, radius, 255, thickness=-1)
            mask = mask // 255
            np.save(limb_mask_path, mask)
            lgr_logger.info(f"Limb mask created — center: {center}, radius: {radius}px")

        arr = cast(da.Array, ds["hmi_m"].data.astype("float32"))
        arrays.append(arr)
        lgr_logger.info(f"  → {year}: {arr.shape[0]} timesteps")

    if not arrays:
        raise RuntimeError("No valid year groups found in zarr store.")
    if mask is None:
        raise RuntimeError("Limb mask could not be created — no valid images found.")

    full_stack = cast(da.Array, da_mod.concatenate(arrays, axis=0))
    lgr_logger.info(f"Total stack shape: {full_stack.shape}")

    return full_stack, mask


def compute_stats(
    img_array: da.Array, mask: NDArray[Any], apply_signumlog: bool = True
) -> dict[str, float | str]:
    """
    Compute per-pixel statistics over the full time stack, inside the solar limb mask.
    Optionally applies signumlog transformation before computing statistics.

    Args:
        img_array (da.Array): shape (T, H, W), float32
        mask (np.ndarray): shape (H, W), values 0 or 1
        apply_signumlog (bool): If True, applies signumlog transform before stats.

    Returns:
        dict with min, max, mean, std, sum, and transform metadata.
    """
    lgr_logger.info(f"Computing statistics on array shape: {img_array.shape}")

    if apply_signumlog:
        lgr_logger.info("Applying signumlog transformation...")
        img_array = signumlog_transform(img_array)

    with cast(Any, ProgressBar)():
        da_mod = cast(Any, da)
        mask_expanded = da_mod.from_array(
            mask[np.newaxis, :, :], chunks=(1, mask.shape[0], mask.shape[1])
        )
        masked = da_mod.where(mask_expanded == 1, img_array, np.nan)

        min_val, max_val, mean_val, std_val, sum_val = da_mod.compute(
            da_mod.nanmin(masked),
            da_mod.nanmax(masked),
            da_mod.nanmean(masked),
            da_mod.nanstd(masked),
            da_mod.nansum(masked),
        )

    return {
        "min": float(min_val),
        "max": float(max_val),
        "mean": float(mean_val),
        "std": float(std_val),
        "sum": float(sum_val),
        "transform": "signumlog" if apply_signumlog else "none",
    }


@hydra.main(
    config_path="../../../configs/",
    config_name="QR_resnet18_train_surya_bench.yaml",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    stat_path = Path(str(cfg.data.input_stat_path))
    stat_path.parent.mkdir(parents=True, exist_ok=True)

    if stat_path.exists():
        lgr_logger.info(f"Statistics found at: {stat_path}")
    else:
        img_array, mask = build_dask_stack_from_zarr(
            zarr_path=Path(str(cfg.data.input_zarr_path)),
            years=list(range(2010, 2025)),
            limb_mask_path=str(cfg.data.limb_mask_path),
        )

        stats = compute_stats(img_array, mask, apply_signumlog=True)
        lgr_logger.info(f"Stats computed: {stats}")

        stat_path.write_text(yaml.dump(stats))


if __name__ == "__main__":
    main()
