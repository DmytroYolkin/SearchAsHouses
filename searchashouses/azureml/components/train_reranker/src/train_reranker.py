"""train_reranker (#69): trains the re-ranker that re-orders the matcher's top k (20) alerts.

Inputs: build_pairs train triplets (their anchors are the training queries), build_pairs test
pairs (only to report the result), build_pairs documents (alert texts), validated alerts
(barcodes, brand, model for the exact-match features), the matcher and its FAISS index.

1. Every query gets its top k candidates from the matcher + index, as in production.
2. Training group = the right alert + the `negatives` best-ranked wrong alerts of the top k
   (queries whose alert is not in the top k are left out: the re-ranker cannot bring it back).
   Loss: softmax cross-entropy over the group, so the right alert must get the highest score
   (listwise; the same idea as the matcher's MultipleNegativesRankingLoss).
3. Only the top cross-encoder layers, its head and the linear layer over
   [cross-encoder, barcode, brand, model, cosine] learn (reranker_model.py), so it trains on CPU.
4. recall@1/5/10 of the matcher order and of the re-ranked order on held-out train alerts (val)
   and on the test queries (EN/NL/FR views of the test alerts) -> metrics.json and MLflow.

Output folder: cross_encoder/, reranker_config.json (weights, settings) and metrics.json.
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import faiss
import numpy as np
import reranker_data as rd
import reranker_model as rm
import torch
from sentence_transformers import SentenceTransformer

LOG_EVERY = 20  # batches between two train_loss points in MLflow
KS = (1, 5, 10)


def mlflow_or_none():
    """The mlflow module inside an Azure ML job, else None (local runs log nothing, #119)."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return None
    try:
        import mlflow
    except ImportError:
        return None
    return mlflow


def retrieve(matcher_dir: Path, index_dir: Path, texts: list[str], k: int):
    """Top k (alert_id, cosine) per text from the matcher and its FAISS index."""
    model = SentenceTransformer(str(matcher_dir), device="cpu")
    index = faiss.read_index(str(index_dir / "alerts.faiss"))
    references = rd.read_jsonl(index_dir / "alerts.jsonl")
    vectors = np.asarray(model.encode(texts, batch_size=64, normalize_embeddings=True),
                         dtype="float32")
    scores, rows = index.search(vectors, k)
    return [[(references[r]["alert_id"], float(s)) for r, s in zip(row, score) if r >= 0]
            for row, score in zip(rows, scores)]


def rerank(model, queries: list[dict], candidates: list[list], alerts: dict, texts: dict):
    """Re-ranked alert IDs per query (alerts without a text keep their place at the end)."""
    ranked = []
    for query, found in zip(queries, candidates):
        ids = [a for a, _ in found if a in texts]
        scores = rm.score(model, query["query"], [alerts.get(a, {}) for a in ids],
                          [texts[a] for a in ids], [c for a, c in found if a in texts])
        order = [ids[i] for i in sorted(range(len(ids)), key=lambda i: -scores[i])]
        ranked.append(order + [a for a, _ in found if a not in texts])
    return ranked


def recall_report(name: str, queries: list[dict], matcher_order: list[list[str]],
                  reranked: list[list[str]]) -> dict:
    """recall@1/5/10 with and without the re-ranker (+ recall@10 per language)."""
    truth = [q["alert_id"] for q in queries]
    out = {f"{name}_queries": len(queries)}
    for k in KS:
        out[f"{name}_matcher_recall_at_{k}"] = rd.recall_at(matcher_order, truth, k)
        out[f"{name}_reranker_recall_at_{k}"] = rd.recall_at(reranked, truth, k)
    for lang in sorted({q["lang"] for q in queries}):
        pick = [i for i, q in enumerate(queries) if q["lang"] == lang]
        sub_truth = [truth[i] for i in pick]
        out[f"{name}_matcher_recall_at_10_lang_{lang}"] = rd.recall_at(
            [matcher_order[i] for i in pick], sub_truth, 10)
        out[f"{name}_reranker_recall_at_10_lang_{lang}"] = rd.recall_at(
            [reranked[i] for i in pick], sub_truth, 10)
    return out


def train(args) -> dict:
    started = time.time()
    mlflow = mlflow_or_none()
    if mlflow:
        mlflow.log_params({k: v for k, v in vars(args).items()
                           if k not in ("pairs", "test", "documents", "alerts", "matcher",
                                        "index", "output")})
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    texts = {d["alert_id"]: d["text"] for d in rd.read_jsonl(Path(args.documents) / "alerts.jsonl")}
    alerts = {a["alert_id"]: a for a in rd.read_jsonl(Path(args.alerts) / "alerts.jsonl")}
    queries = rd.train_queries(rd.read_jsonl(Path(args.pairs) / "pairs.jsonl"))
    train_q, val_q = rd.split_by_alert(queries, args.val_share, args.seed)
    train_q = rd.sample(train_q, args.max_queries, args.seed)
    val_q = rd.sample(val_q, args.max_val, args.seed)
    test_q = rd.test_queries(rd.read_jsonl(Path(args.test) / "pairs.jsonl"))
    print(f"queries: {len(train_q)} train, {len(val_q)} validation, {len(test_q)} test")

    found = retrieve(Path(args.matcher), Path(args.index),
                     [q["query"] for q in train_q + val_q + test_q], args.candidates)
    found_train = found[:len(train_q)]
    found_val = found[len(train_q):len(train_q) + len(val_q)]
    found_test = found[len(train_q) + len(val_q):]
    groups = [(q, g) for q, cands in zip(train_q, found_train)
              if (g := rd.training_group(q, cands, args.negatives)) and len(g) > 1]
    print(f"{len(groups)} training groups (right alert in the top {args.candidates}), "
          f"retrieval {time.time() - started:.0f} s")

    model = rm.load_base(args.model_name, args.model_revision, args.max_length)
    trainable = rm.freeze_lower_layers(model, args.unfreeze_layers)
    print(f"trainable parameters: {trainable:,} (top {args.unfreeze_layers} layers + heads)")
    head = list(model.combine.parameters())
    body = [p for n, p in model.named_parameters()
            if p.requires_grad and not n.startswith("combine")]
    optimizer = torch.optim.AdamW([{"params": body, "lr": args.lr},
                                   {"params": head, "lr": args.head_lr}])

    losses, batch_number = [], 0
    for epoch in range(1, args.epochs + 1):
        model.eval()  # no dropout: much faster attention on CPU (#24); gradients still flow
        random.Random(args.seed + epoch).shuffle(groups)
        total, steps = 0.0, 0
        for start in range(0, len(groups), args.groups_per_batch):
            batch = groups[start:start + args.groups_per_batch]
            size = min(len(g) for _, g in batch)  # same group size in a batch (cut to the smallest)
            pair_q, pair_t, extra = [], [], []
            for q, g in batch:
                g = g[:size]
                pair_q += [q["query"]] * size
                pair_t += [texts.get(a, "") for a, _ in g]
                extra.append(rm.extra_inputs(q["query"], [alerts.get(a, {}) for a, _ in g],
                                             [c for _, c in g]))
            scores = model(pair_q, pair_t, torch.cat(extra)).view(len(batch), size)
            right = torch.zeros(len(batch), dtype=torch.long)  # the right alert is first
            loss = torch.nn.functional.cross_entropy(scores, right)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, steps, batch_number = total + loss.item(), steps + 1, batch_number + 1
            if mlflow and batch_number % LOG_EVERY == 0:
                mlflow.log_metric("train_loss", loss.item(), step=batch_number)
            if batch_number % 100 == 0:
                seconds = time.time() - started
                print(f"batch {batch_number}: loss {total / steps:.4f} ({seconds:.0f} s)")
        losses.append(total / max(steps, 1))
        if mlflow:
            mlflow.log_metric("epoch_loss", losses[-1], step=epoch)
        print(f"epoch {epoch}: train loss {losses[-1]:.4f} ({time.time() - started:.0f} s)")

    model.eval()
    metrics = {}
    for name, qs, cands in (("val", val_q, found_val), ("test", test_q, found_test)):
        began = time.time()
        reranked = rerank(model, qs, cands, alerts, texts)
        metrics.update(recall_report(name, qs, [[a for a, _ in c] for c in cands], reranked))
        per_query = (time.time() - began) / max(len(qs), 1)
        metrics[f"{name}_rerank_ms_per_query"] = round(per_query * 1000)
    weights = rm.weights(model)
    metrics.update({f"weight_{k}": v for k, v in weights.items()})
    metrics.update({"final_epoch_loss": losses[-1] if losses else None,
                    "train_groups": len(groups), "train_seconds": round(time.time() - started)})
    print(json.dumps(metrics, indent=2))

    out = Path(args.output)
    rm.save(model, out, {"base_model": args.model_name, "base_revision": args.model_revision,
                         "candidates": args.candidates, "unfreeze_layers": args.unfreeze_layers})
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if mlflow:
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        mlflow.log_dict(json.loads((out / "reranker_config.json").read_text(encoding="utf-8")),
                        "reranker_config.json")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", required=True, help="build_pairs train folder (pairs.jsonl)")
    parser.add_argument("--test", required=True, help="build_pairs test folder (pairs.jsonl)")
    parser.add_argument("--documents", required=True, help="build_pairs documents folder")
    parser.add_argument("--alerts", required=True, help="validate_alerts output (alerts.jsonl)")
    parser.add_argument("--matcher", required=True, help="train_matcher model folder")
    parser.add_argument("--index", required=True, help="build_index output folder")
    parser.add_argument("--output", required=True, help="folder for the trained re-ranker")
    parser.add_argument("--model-name", default=rm.BASE_MODEL)
    parser.add_argument("--model-revision", default=rm.BASE_REVISION)
    parser.add_argument("--candidates", type=int, default=20, help="top k of the matcher")
    parser.add_argument("--negatives", type=int, default=7, help="wrong alerts per group")
    parser.add_argument("--max-queries", type=int, default=3000, help="0 = all train queries")
    parser.add_argument("--max-val", type=int, default=300, help="0 = all validation queries")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--groups-per-batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5, help="cross-encoder layers")
    parser.add_argument("--head-lr", type=float, default=1e-2, help="linear layer over the inputs")
    parser.add_argument("--unfreeze-layers", type=int, default=4, help="top layers that learn")
    parser.add_argument("--max-length", type=int, default=128, help="tokens per pair")
    parser.add_argument("--val-share", type=float, default=0.05, help="share of the alerts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
