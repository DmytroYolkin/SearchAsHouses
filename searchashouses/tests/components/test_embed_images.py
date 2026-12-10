"""embed_images (#76): batching and records with a fake encoder (no CLIP download in CI)."""

import importlib.util
import json
from pathlib import Path

import pytest

Image = pytest.importorskip("PIL.Image")
PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
SRC = PROJECT / "azureml" / "components" / "embed_images" / "src" / "embed_images.py"
spec = importlib.util.spec_from_file_location("embed_images", SRC)
embed_images = importlib.util.module_from_spec(spec)
spec.loader.exec_module(embed_images)


class FakeEncoder:
    """Mean colour of each image as a 3-number vector; records the batch sizes it saw."""

    def __init__(self):
        self.batches = []

    def __call__(self, images):
        self.batches.append(len(images))
        return [[sum(px[c] for px in image.getdata()) / (255 * image.width * image.height)
                 for c in range(3)] for image in images]


def photo_folder(tmp_path, colours):
    """images/<xx>/<n>.jpg for each colour + photo_subset.csv, like abo_photos:1."""
    paths = []
    for n, colour in enumerate(colours):
        path = tmp_path / "images" / f"{n:02d}" / f"{n}.jpg"
        path.parent.mkdir(parents=True)
        Image.new("RGB", (8, 8), colour).save(path)
        paths.append(str(path))
    csv = tmp_path / "photo_subset.csv"
    csv.write_text("item_id,image_id,path\n", encoding="utf-8")
    return paths + [str(csv)]


def test_images_go_through_the_model_in_batches(tmp_path):
    paths = photo_folder(tmp_path, [(255, 0, 0)] * 5)
    encoder = FakeEncoder()
    records = embed_images.embed_files(paths, encoder, str(tmp_path), batch_size=2)
    assert encoder.batches == [2, 2, 1]  # 5 photos in batches of 2
    assert len(records) == len(paths)  # one line per file: the parallel job counts them
    assert records[0]["image"] == "images/00/0.jpg"  # relative ID with forward slashes
    assert round(records[0]["embedding"][0], 1) == 1.0 and records[0]["embedding"][2] < 0.1


def test_other_files_are_skipped_and_broken_photos_reported(tmp_path):
    paths = photo_folder(tmp_path, [(0, 0, 255)])
    broken = tmp_path / "images" / "broken.jpg"
    broken.write_bytes(b"not a jpeg")
    records = embed_images.embed_files(paths + [str(broken)], FakeEncoder(), str(tmp_path), 32)
    assert "embedding" in records[0]
    assert records[1] == {"image": "photo_subset.csv", "skipped": "not an image"}
    assert records[2]["image"] == "images/broken.jpg" and "error" in records[2]
    assert "embedding" not in records[2]


def test_run_returns_json_lines_in_input_order(tmp_path, monkeypatch):
    paths = photo_folder(tmp_path, [(0, 255, 0), (255, 255, 255)])
    monkeypatch.setattr(embed_images, "ENCODER", FakeEncoder())
    monkeypatch.setattr(embed_images, "ARGS", type("Args", (), {
        "root": str(tmp_path), "batch_size": 8})())
    lines = embed_images.run(paths)
    images = [json.loads(line)["image"] for line in lines]
    assert images == ["images/00/0.jpg", "images/01/1.jpg", "photo_subset.csv"]


def test_the_model_is_pinned_and_openly_licensed():
    name, revision = embed_images.MODEL
    assert name == "laion/CLIP-ViT-B-32-laion2B-s34B-b79K" and len(revision) == 40
