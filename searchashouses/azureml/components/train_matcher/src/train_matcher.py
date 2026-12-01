"""train_matcher (#21): fine-tunes a multilingual sentence encoder that matches listings to alerts.

Input: the `train` output of build_pairs (pairs.jsonl: anchor, positive, negative, alert_id).
The encoder turns a text into a vector; a listing and the alert about the same product should get
vectors that point the same way (high cosine similarity), so build_index (#23) can find the alert
of a listing with a nearest-neighbour search.

Loss: MultipleNegativesRankingLoss (contrastive). For each anchor in a batch, the right alert
text must score higher than every other alert text in the batch and every hard negative (a
similar ABO listing of another brand). Only the top encoder layers learn, so it trains on CPU.

sentence-transformers' Trainer needs the `datasets` and `accelerate` packages, which are not in
the train-cpu image, so this is a plain PyTorch loop that calls the library's loss directly.

Output folder: the fine-tuned SentenceTransformer (model.save), matcher_config.json and
metrics.json (validation recall@10 before and after training). In Azure ML the settings, the
train loss (every LOG_EVERY batches and per epoch) and the metrics also go to MLflow (#22).
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import matcher_pairs as mp
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss

BASE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BASE_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"  # pinned, the same as train_hazard
LOG_EVERY = 20  # batches between two train_loss points in MLflow


def freeze_lower_layers(model, unfreeze_layers: int) -> int:
    """Freeze the whole encoder, then unfreeze its top `unfreeze_layers` transformer layers."""
    encoder = model[0].auto_model  # the BertModel inside the SentenceTransformer
    for parameter in model.parameters():
        parameter.requires_grad = False
    layers = encoder.encoder.layer
    for layer in layers[len(layers) - unfreeze_layers:] if unfreeze_layers else []:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def val_recall(model, val_pairs: list[dict], all_pairs: list[dict], k: int = 10) -> float:
    """Recall@k of the validation anchors against the texts of all alerts (like the index)."""
    if not val_pairs:
        return 0.0
    alerts = {p["alert_id"]: p["positive"] for p in all_pairs}
    ids = list(alerts)
    docs = model.encode([alerts[i] for i in ids], batch_size=64, convert_to_tensor=True,
                        normalize_embeddings=True)
    queries = model.encode([p["anchor"] for p in val_pairs], batch_size=64,
                           convert_to_tensor=True, normalize_embeddings=True)
    top = torch.topk(queries @ docs.T, k=min(k, len(ids)), dim=1).indices.tolist()
    return mp.recall_at_k([[ids[j] for j in row] for row in top],
                          [p["alert_id"] for p in val_pairs], k)


def mlflow_or_none():
    """The mlflow module inside an Azure ML job, else None (local runs log nothing).

    Azure ML sets MLFLOW_TRACKING_URI in every job, so mlflow.log_* writes to the job's run.
    On a laptop the variable is not set; MLflow would then fall back to a local SQLite store
    that mlflow-skinny cannot use and crash (#119).
    """
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return None
    try:
        import mlflow
    except ImportError:
        return None
    return mlflow


def log_results(mlflow, metrics: dict) -> None:
    """The numbers of metrics.json as MLflow metrics (missing values are skipped)."""
    mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})


def train(args) -> dict:
    started = time.time()
    mlflow = mlflow_or_none()
    if mlflow:
        mlflow.log_params({k: v for k, v in vars(args).items() if k not in ("pairs", "output")})
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    pairs = mp.load_pairs(args.pairs, args.max_pairs, args.seed)
    train_pairs, val_pairs = mp.split_by_alert(pairs, args.val_share, args.seed)
    print(f"{len(train_pairs)} train / {len(val_pairs)} validation pairs")

    model = SentenceTransformer(args.model_name, revision=args.model_revision, device="cpu")
    model.max_seq_length = args.max_length
    trainable = freeze_lower_layers(model, args.unfreeze_layers)
    print(f"trainable parameters: {trainable:,} (top {args.unfreeze_layers} layers)")
    recall_before = val_recall(model, val_pairs, pairs)
    print(f"validation recall@10 before training: {recall_before:.3f}")

    loss_fn = MultipleNegativesRankingLoss(model)  # scale 20, cosine similarity
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    losses, batch_number = [], 0  # batch_number counts batches over all epochs
    for epoch in range(1, args.epochs + 1):
        # eval mode = no dropout: much faster attention on CPU (measured in #24); still trains.
        model.eval()
        total, steps = 0.0, 0
        for batch in mp.batches_without_duplicates(train_pairs, args.batch_size, args.seed + epoch):
            features = [model.preprocess([p[column] for p in batch])
                        for column in ("anchor", "positive", "negative")]
            loss = loss_fn(features, None)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, steps, batch_number = total + loss.item(), steps + 1, batch_number + 1
            if mlflow and batch_number % LOG_EVERY == 0:
                mlflow.log_metric("train_loss", loss.item(), step=batch_number)
        losses.append(total / steps)
        if mlflow:
            mlflow.log_metric("epoch_loss", losses[-1], step=epoch)
        print(f"epoch {epoch}: train loss {losses[-1]:.4f} ({time.time() - started:.0f} s)")

    recall_after = val_recall(model, val_pairs, pairs)
    print(f"validation recall@10 after training: {recall_after:.3f}")
    metrics = {"val_recall_at_10_before": recall_before, "val_recall_at_10": recall_after,
               "final_epoch_loss": losses[-1] if losses else None, "train_pairs": len(train_pairs),
               "val_pairs": len(val_pairs), "train_seconds": round(time.time() - started)}

    out = Path(args.output)
    model.save(str(out))
    config = {"base_model": args.model_name, "base_revision": args.model_revision,
              "max_length": args.max_length, "unfreeze_layers": args.unfreeze_layers,
              "similarity": "cosine (normalized vectors)"}
    (out / "matcher_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if mlflow:
        log_results(mlflow, metrics)
        mlflow.log_dict(config, "matcher_config.json")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", required=True, help="build_pairs train folder (pairs.jsonl)")
    parser.add_argument("--output", required=True, help="folder for the trained model")
    parser.add_argument("--model-name", default=BASE_MODEL)
    parser.add_argument("--model-revision", default=BASE_REVISION)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=128, help="tokens per text")
    parser.add_argument("--unfreeze-layers", type=int, default=4, help="top layers that learn")
    parser.add_argument("--val-share", type=float, default=0.05, help="share of the alerts")
    parser.add_argument("--max-pairs", type=int, default=0, help="0 = all pairs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    metrics = train(args)
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
