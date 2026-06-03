from pathlib import Path

import pandas as pd
from PIL import Image

from dogbreed.dataset import DogBreedDataset, LabelMapping, stratified_train_valid_split
from dogbreed.transforms import build_eval_transform


def test_label_mapping_is_stable_and_roundtrips():
    mapping = LabelMapping.from_breeds(["beagle", "akita", "beagle"])

    assert mapping.breed2idx == {"akita": 0, "beagle": 1}
    assert mapping.idx2breed == {0: "akita", 1: "beagle"}

    restored = LabelMapping.from_json_dict(mapping.to_json_dict())
    assert restored == mapping


def test_dataset_loads_rgb_image(tmp_path: Path):
    image_dir = tmp_path / "train"
    image_dir.mkdir()
    Image.new("L", (32, 32), color=128).save(image_dir / "abc.jpg")

    df = pd.DataFrame({"id": ["abc"], "breed": ["akita"], "label_idx": [0]})
    dataset = DogBreedDataset(df, image_dir, transform=build_eval_transform(32))

    image, label, image_id = dataset[0]

    assert tuple(image.shape) == (3, 32, 32)
    assert label == 0
    assert image_id == "abc"


def test_stratified_split_keeps_all_classes():
    df = pd.DataFrame(
        {
            "id": [f"id_{i}" for i in range(20)],
            "breed": ["a"] * 10 + ["b"] * 10,
            "label_idx": [0] * 10 + [1] * 10,
        }
    )

    train_df, valid_df = stratified_train_valid_split(df, valid_size=0.2, seed=0)

    assert set(train_df["breed"]) == {"a", "b"}
    assert set(valid_df["breed"]) == {"a", "b"}
    assert len(train_df) == 16
    assert len(valid_df) == 4
