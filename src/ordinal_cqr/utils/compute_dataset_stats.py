import os
from typing import Any, cast

import cv2  # pyright: ignore[reportMissingImports]
import dask.array as da
import hydra
import numpy as np
import yaml
from dask.delayed import delayed  # pyright: ignore[reportUnknownVariableType]
from dask.diagnostics.progress import ProgressBar
from loguru import logger as lgr_logger
from numpy.typing import NDArray
from omegaconf import DictConfig
from torchvision.io import read_image  # pyright: ignore[reportMissingTypeStubs]


def create_solar_limb_mask(
    image_path: str, threshold_value: int = 10
) -> tuple[NDArray[Any], NDArray[Any], tuple[int, int], int]:
    """
    Creates a binary mask for the solar disk from a Helioviewer JPEG/PNG.

    Args:
        image_path (str): Path to the image file.
        threshold_value (int): Pixel value to separate Space (0) from Disk.
                               10 is usually safe to catch the disk edge
                               while ignoring compression noise.

    Returns:
        mask (numpy array): 0 for space, 1 for solar disk.
        img (numpy array): Loaded grayscale image.
        center (tuple): (x, y) coordinates of the sun center.
        radius (int): Radius of the solar disk in pixels.
    """
    cv2_mod = cast(Any, cv2)
    img = cast(NDArray[Any] | None, cv2_mod.imread(image_path, cv2_mod.IMREAD_GRAYSCALE))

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

    np.save("../../data/limb_mask.npy", mask)

    return mask, img, center, radius


def read_image_to_numpy(path: str) -> NDArray[Any]:
    tensor = cast(Any, read_image)(path)
    return cast(NDArray[Any], tensor.numpy())


def compute_stats(img_array: da.Array, mask: NDArray[Any]) -> dict[str, float]:
    lgr_logger.info(f"Computing statistics on array shape: {img_array.shape}")

    with cast(Any, ProgressBar)():
        da_mod = cast(Any, da)
        typed_array = cast(Any, img_array).astype("float32")
        mask_expanded = mask[None, None, :, :]
        masked = da_mod.where(mask_expanded == 1, typed_array, np.nan)

        min_val, max_val, mean_val, std_val = da_mod.compute(
            da_mod.nanmin(masked),
            da_mod.nanmax(masked),
            da_mod.nanmean(masked),
            da_mod.nanstd(masked),
        )

        sum_val = da_mod.nansum(masked).compute()

    return {
        "min": float(min_val),
        "max": float(max_val),
        "sum": float(sum_val),
        "mean": float(mean_val),
        "std": float(std_val),
    }


def build_dask_stack(cfg: DictConfig) -> da.Array:
    h, w = int(cfg.data.input.dim), int(cfg.data.input.dim)
    ext = str(cfg.data.input.ext)
    da_mod = cast(Any, da)

    file_paths: list[str] = []
    for root, _dirs, files in os.walk(str(cfg.data.input.path)):
        for file in files:
            if file.endswith(ext):
                file_paths.append(os.path.join(root, file))

    if not file_paths:
        lgr_logger.warning("No files found!")
        return cast(da.Array, da_mod.empty((0, h, w), dtype="float32"))

    lgr_logger.info(f"Found {len(file_paths)} images.")

    lazy_imread = cast(Any, delayed)(read_image_to_numpy)
    delayed_arrays = [lazy_imread(fp) for fp in file_paths]

    img_array = da_mod.stack(
        [
            da_mod.from_delayed(d, shape=(1, h, w), dtype="uint8")
            for d in delayed_arrays
        ],
        axis=0,
    )

    return cast(da.Array, img_array)


@hydra.main(
    config_path="../../configs/",
    config_name="alexnet_helioviewer_config.yaml",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    limb_mask_path = str(cfg.data.limb_mask_path)
    if os.path.exists(limb_mask_path):
        lgr_logger.info(f"Mask array found at: {limb_mask_path}")
        mask = cast(NDArray[Any], np.load(limb_mask_path))
    else:
        lgr_logger.info("Creating limb mask")
        ref_mask_img_path = os.path.join(
            str(cfg.data.input.path),
            "2010/12/06",
            str(cfg.data.ref_mask_img),
        )
        mask, _img, _center, _radius = create_solar_limb_mask(ref_mask_img_path)

    stat_path = str(cfg.data.input_stat_path)
    os.makedirs(os.path.dirname(stat_path), exist_ok=True)

    if os.path.exists(stat_path):
        lgr_logger.info(f"Statistics found at: {stat_path}")
    else:
        img_array = build_dask_stack(cfg)
        if img_array.shape[0] > 0:
            stats = compute_stats(img_array, mask)

            lgr_logger.info(f"Stats computed: {stats}")
            with open(stat_path, "w") as file:
                yaml.dump(stats, file)
        else:
            lgr_logger.error("Image array is empty. No stats computed.")


if __name__ == "__main__":
    main()