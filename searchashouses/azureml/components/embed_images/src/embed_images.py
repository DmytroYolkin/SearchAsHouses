"""embed_images (#76): embed product photos with CLIP, as an Azure ML parallel job.

Input: a folder of images, here the ABO photo subset (data asset abo_photos:1: images/<xx>/<id>
.jpg + photo_subset.csv). The parallel job gives every worker process mini-batches of file paths;
each process calls init() once (loads CLIP) and run() for each mini-batch. Inside a mini-batch the
images go through the model in batches of --batch-size, so memory stays small.

Model: laion/CLIP-ViT-B-32-laion2B-s34B-b79K (OpenCLIP ViT-B/32 trained on LAION-2B, MIT licence,
transformers format), pinned to a revision; chosen over openai/clip-vit-base-patch32 because that
repo states no licence. Only the image tower is used. The embedding is the projected image
feature (512 numbers), L2-normalized, so a dot product is the cosine similarity, as in
build_index. CPU only: torch threads = --threads per process.

Output: one JSON line per file of the mini-batch, in the same order (the parallel job counts the
returned lines): {"image": path relative to the input folder, "embedding": [512 numbers]}, or
{"image", "skipped": "not an image"} for other files (photo_subset.csv), or {"image", "error"}
for a photo that cannot be read, so one broken file does not fail the job.
"""

import argparse
import json
import os
from pathlib import Path

MODEL = ("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", "1a25a446712ba5ee05982a381eed697ef9b435cf")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
DECIMALS = 6  # enough for cosine similarity, a third of the size of full floats


def is_image(path: str) -> bool:
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def relative(path: str, root: str | None) -> str:
    """The file's path inside the input folder, with forward slashes (the image's ID)."""
    if root:
        try:
            return Path(os.path.relpath(path, root)).as_posix()
        except ValueError:  # another drive on Windows: keep the name
            pass
    return Path(path).name


def load_rgb(path: str):
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def embed_files(paths: list[str], encode, root: str | None, batch_size: int,
                load=load_rgb) -> list[dict]:
    """One record per path, in order. encode(images) -> one normalized vector per image."""
    records: list[dict] = [{"image": relative(p, root)} for p in paths]
    todo = []  # (index, image) of the photos that opened
    for i, path in enumerate(paths):
        if not is_image(path):
            records[i]["skipped"] = "not an image"
            continue
        try:
            todo.append((i, load(path)))
        except Exception as error:  # broken or unreadable file
            records[i]["error"] = f"{type(error).__name__}: {error}"[:200]
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        vectors = encode([image for _, image in batch])
        for (i, _), vector in zip(batch, vectors):
            records[i]["embedding"] = [round(float(x), DECIMALS) for x in vector]
    return records


class ClipEncoder:
    """CLIP's image tower: PIL images -> L2-normalized 512-number vectors."""

    def __init__(self, threads: int):
        import torch
        from transformers import CLIPImageProcessor, CLIPModel

        torch.set_num_threads(threads)
        name, revision = MODEL
        self.torch = torch
        self.processor = CLIPImageProcessor.from_pretrained(name, revision=revision)
        self.model = CLIPModel.from_pretrained(name, revision=revision).eval()

    def __call__(self, images: list) -> list[list[float]]:
        with self.torch.inference_mode():
            pixels = self.processor(images=images, return_tensors="pt")["pixel_values"]
            output = self.model.get_image_features(pixel_values=pixels)
            # transformers 5 returns an output object; its pooler_output is the projected feature
            features = output if isinstance(output, self.torch.Tensor) else output.pooler_output
            features = self.torch.nn.functional.normalize(features, dim=-1)
        return features.tolist()


ARGS = None
ENCODER = None


def init():
    """Called once per worker process by the parallel job: read the settings, load CLIP."""
    global ARGS, ENCODER
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", default=None)  # the input folder, for relative image IDs
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    ARGS, _ = parser.parse_known_args()  # the parallel job adds its own arguments too
    ENCODER = ClipEncoder(ARGS.threads)
    print("embed_images: CLIP loaded,", vars(ARGS))


def run(mini_batch):
    """Called for each mini-batch (a list of file paths): one JSON line per file."""
    records = embed_files([str(p) for p in mini_batch], ENCODER, ARGS.root, ARGS.batch_size)
    done = sum("embedding" in r for r in records)
    failed = sum("error" in r for r in records)
    print(f"embed_images: {len(records)} files, {done} embedded, {failed} failed")
    return [json.dumps(r) for r in records]
