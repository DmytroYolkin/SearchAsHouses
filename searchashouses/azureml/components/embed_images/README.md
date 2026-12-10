# embed_images

Parallel job that embeds product photos with CLIP for image similarity (#76; the matching use comes in #77).

- **Input:** `images`, a folder of photos. Here the ABO photo subset `abo_photos:1`: 4,890 small JPEGs under `images/<xx>/<id>.jpg`, plus `photo_subset.csv`.
- **Model:** `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` (OpenCLIP ViT-B/32 trained on LAION-2B, MIT licence, transformers format), pinned revision `1a25a44`. Only the image tower is used.
  - `openai/clip-vit-base-patch32` was not chosen because its repo states no licence.
  - Without torchvision, transformers uses CLIP's PIL image processor.
- **How it runs:**
  - Files are cut into mini-batches of 64 and handled by 2 processes x 2 torch threads (the 4 vCPUs of one D4s_v3 node).
  - `init()` loads CLIP once per process. `run()` reads the photos as RGB and sends them through the model in batches of `batch_size` (32).
  - Each embedding is L2-normalized, so a dot product is the cosine similarity (as in `build_index`).
- **Output:** `embeddings/parallel_run_step.txt`, one JSON line per file:
  - a photo: `{"image": "images/c3/c35dada8.jpg", "embedding": [512 numbers]}`
  - another file (`photo_subset.csv`): `{"image", "skipped": "not an image"}`
  - a broken photo: `{"image", "error"}`
  - The image path is relative to the input folder: `photo_subset.csv`'s `path` with `images/` in front.
- **Environment:** `embed-cpu:1` (`azureml/environments/embed-cpu.yml`): translate-cpu without the MarianMT tokenizer packages, plus Pillow. train-cpu and translate-cpu stay unchanged.

Files: `component.yml`, `src/embed_images.py`, `cluster_run.yml` (the run on `abo_photos:1`). Unit test: `tests/components/test_embed_images.py` (batching, skipped and broken files, output order; with a fake encoder, so CI downloads no model).

Commands run from `searchashouses/`:
```bash
az ml environment create -f azureml/environments/embed-cpu.yml
az ml job create -f azureml/components/embed_images/cluster_run.yml
```
Cost: about 10-15 min of cpu-cluster ($0.204/h), plus the first image build of `embed-cpu`.
