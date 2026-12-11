import os
import re
from typing import Any, cast

import datasets  # pyright: ignore[reportMissingImports]
import hydra
import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
from omegaconf import DictConfig


def extract_time_from_filename(file_name: str) -> str:
    match = re.search(r"\d{4}\.\d{2}\.\d{2}_\d{2}\.\d{2}\.\d{2}", file_name)
    if match is None:
        raise ValueError(f"Could not extract timestamp from filename: {file_name}")
    return match.group()


def create_input_data_df(data_dir: str, file_ext: str) -> pd.DataFrame:
    input_data_dict: dict[str, list[str]] = {
        "timestamp": [],
        "input": [],
    }
    for root, _dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith(file_ext):
                input_data_dict["timestamp"].append(extract_time_from_filename(file))
                input_data_dict["input"].append(os.path.join(root, file))
    df = pd.DataFrame(input_data_dict)
    df["timestamp"] = cast(Any, pd).to_datetime(
        df["timestamp"], format="%Y.%m.%d_%H.%M.%S"
    )

    return df


def map_cls_to_intensity(each_cls: str) -> float:
    mapping_dict = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}

    if each_cls == "FQ":
        return 1e-9
    goes_cls = each_cls[0]
    sub_cls = float(each_cls[1:])
    sub_cls = 0.1 if sub_cls == 0 else sub_cls
    return mapping_dict[goes_cls] * sub_cls


def add_max_intensity(df: pd.DataFrame) -> pd.DataFrame:
    df["max_intensity"] = cast(Any, df["max_goes_class"]).map(map_cls_to_intensity)
    return df


@hydra.main(
    config_path="../../../configs/",
    config_name="QR_resnet18_train.yaml",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    ds = cast(Any, datasets).load_dataset(cfg.data.repo)
    df_train = add_max_intensity(cast(pd.DataFrame, ds["train"].to_pandas()))
    df_val_leaky = add_max_intensity(
        cast(pd.DataFrame, ds["leaky_validation"].to_pandas())
    )
    df_val = add_max_intensity(cast(pd.DataFrame, ds["validation"].to_pandas()))
    df_test = add_max_intensity(cast(pd.DataFrame, ds["test"].to_pandas()))

    df_input = create_input_data_df(
        data_dir=str(cfg.data.input.path), file_ext=str(cfg.data.input.ext)
    )
    output_dir = str(cfg.data.flare_index.path)
    cast(Any, df_input).to_csv(output_dir + "helioviewer_mag_input.csv", index=False)
    cast(Any, df_train).to_csv(output_dir + "train.csv", index=False)
    cast(Any, df_val_leaky).to_csv(output_dir + "leaky_validation.csv", index=False)
    cast(Any, df_val).to_csv(output_dir + "validation.csv", index=False)
    cast(Any, df_test).to_csv(output_dir + "test.csv", index=False)


if __name__ == "__main__":
    main()
