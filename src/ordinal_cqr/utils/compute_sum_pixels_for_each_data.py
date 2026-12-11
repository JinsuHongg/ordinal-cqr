from typing import Any, cast

import hydra
import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
import torch
from omegaconf import DictConfig

from ordinal_cqr.datamodules import FlareHelioviewerRegDataModule


@hydra.main(
    config_path="../../../configs/",
    config_name="MCD_resnet34_train.yaml",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    datamodule = FlareHelioviewerRegDataModule(cfg=cfg)
    datamodule.batch_size = 1
    datamodule.setup(stage="test")

    test_loader = datamodule.test_dataloader()
    test_ds = cast(Any, datamodule.test_ds)
    limb_mask = cast(torch.Tensor, test_ds.limb_mask)

    for x, _target, time in test_loader:
        x_inversed = torch.abs(x)
        img_sum = float((x_inversed * limb_mask).sum().item())

        parsed_time = cast(Any, pd).to_datetime(time[0])
        test_ds.index.loc[parsed_time, "pixel_sum"] = img_sum

    test_ds.index.to_csv("../../assets/data/test_pixel_sum.csv", index=False)


if __name__ == "__main__":
    main()
