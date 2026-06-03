from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset


@dataclass(frozen=True)
class LabelMapping:
    breed2idx: dict[str, int]
    idx2breed: dict[int, str]

    @property
    def num_classes(self) -> int:
        return len(self.breed2idx)

    @classmethod
    def from_breeds(cls, breeds: list[str]) -> "LabelMapping":
        # Sorting makes class ids stable across machines and notebook runs.
        unique_breeds = sorted(set(breeds))
        breed2idx = {breed: idx for idx, breed in enumerate(unique_breeds)}
        idx2breed = {idx: breed for breed, idx in breed2idx.items()}
        return cls(breed2idx=breed2idx, idx2breed=idx2breed)

    def to_json_dict(self) -> dict[str, object]:
        return {
            "breed2idx": self.breed2idx,
            "idx2breed": {str(k): v for k, v in self.idx2breed.items()},
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, object]) -> "LabelMapping":
        breed2idx = {str(k): int(v) for k, v in dict(data["breed2idx"]).items()}
        idx2breed = {int(k): str(v) for k, v in dict(data["idx2breed"]).items()}
        return cls(breed2idx=breed2idx, idx2breed=idx2breed)


def load_labels(labels_csv: str | Path) -> tuple[pd.DataFrame, LabelMapping]:
    labels_df = pd.read_csv(labels_csv)
    if "id" not in labels_df.columns or "breed" not in labels_df.columns:
        raise ValueError("labels.csv must contain columns: id, breed")

    mapping = LabelMapping.from_breeds(labels_df["breed"].tolist())
    labels_df = labels_df.copy()
    labels_df["label_idx"] = labels_df["breed"].map(mapping.breed2idx).astype(int)
    return labels_df, mapping


def stratified_train_valid_split(
    labels_df: pd.DataFrame,
    valid_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=valid_size, random_state=seed)
    train_idx, valid_idx = next(splitter.split(labels_df["id"], labels_df["breed"]))
    train_df = labels_df.iloc[train_idx].reset_index(drop=True)
    valid_df = labels_df.iloc[valid_idx].reset_index(drop=True)
    return train_df, valid_df


class DogBreedDataset(Dataset):
    def __init__(
        self,
        labels_df: pd.DataFrame,
        image_dir: str | Path,
        transform: Callable | None = None,
        has_labels: bool = True,
    ) -> None:
        self.labels_df = labels_df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.has_labels = has_labels

    def __len__(self) -> int:
        return len(self.labels_df)

    def __getitem__(self, idx: int):
        row = self.labels_df.iloc[idx]
        image_id = str(row["id"])
        image_path = self.image_dir / f"{image_id}.jpg"

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        if self.has_labels:
            return image, int(row["label_idx"]), image_id
        return image, image_id


def make_test_dataframe(test_dir: str | Path) -> pd.DataFrame:
    test_dir = Path(test_dir)
    ids = sorted(path.stem for path in test_dir.glob("*.jpg"))
    if not ids:
        raise FileNotFoundError(f"No .jpg images found in {test_dir}")
    return pd.DataFrame({"id": ids})
