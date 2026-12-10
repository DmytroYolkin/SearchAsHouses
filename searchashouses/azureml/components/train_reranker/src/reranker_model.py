"""The re-ranker model (#69): a cross-encoder score plus exact-match features, combined linearly.

The matcher is a bi-encoder: it turns the listing and the alert into vectors separately, which is
fast enough to search 12,000 alerts. A cross-encoder reads the listing and ONE alert together in a
single pass, so attention can compare their words directly: more exact, but too slow for every
alert, so it only re-orders the matcher's top k (20). Base model:
cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (Apache 2.0, trained for search relevance on mMARCO in
14 languages including Dutch, French and English).

Final score of one (listing, alert) candidate:
    w_ce * cross_encoder_logit + w_barcode * barcode + w_brand * brand + w_model * model
    + w_cosine * matcher_cosine + bias
The weights are one small linear layer trained together with the top layers of the cross-encoder;
they are saved in reranker_config.json as plain numbers, so the importance of every feature can
be read directly.
"""

import json
from pathlib import Path

import reranker_features as rf
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
BASE_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"  # pinned
INPUTS = ["cross_encoder", *rf.FEATURES, "cosine"]  # order of the linear layer's inputs


class Reranker(torch.nn.Module):
    def __init__(self, cross_encoder, tokenizer, max_length: int):
        super().__init__()
        self.cross_encoder, self.tokenizer, self.max_length = cross_encoder, tokenizer, max_length
        self.combine = torch.nn.Linear(len(INPUTS), 1)
        with torch.no_grad():  # start as "cross-encoder only"; the features earn their weight
            self.combine.weight.zero_()
            self.combine.weight[0, 0] = 1.0
            self.combine.bias.zero_()

    def forward(self, queries: list[str], alert_texts: list[str], extra: torch.Tensor):
        """Scores of (query, alert text) pairs; extra = exact-match features + cosine per pair."""
        encoded = self.tokenizer(queries, alert_texts, truncation=True, max_length=self.max_length,
                                 padding=True, return_tensors="pt")
        logits = self.cross_encoder(**encoded).logits[:, :1]
        return self.combine(torch.cat([logits, extra], dim=1)).squeeze(1)


def load_base(name: str = BASE_MODEL, revision: str = BASE_REVISION, max_length: int = 128):
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    cross_encoder = AutoModelForSequenceClassification.from_pretrained(name, revision=revision)
    return Reranker(cross_encoder, tokenizer, max_length)


def freeze_lower_layers(model: Reranker, unfreeze_layers: int) -> int:
    """Only the top transformer layers, the classifier head and the linear layer learn.

    The word embeddings alone hold ~96M of the 118M parameters (250k-word multilingual
    vocabulary); freezing them and the lower layers keeps CPU training short.
    """
    for parameter in model.parameters():
        parameter.requires_grad = False
    layers = model.cross_encoder.base_model.encoder.layer
    for layer in layers[len(layers) - unfreeze_layers:] if unfreeze_layers else []:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    for parameter in model.cross_encoder.classifier.parameters():
        parameter.requires_grad = True
    for parameter in model.combine.parameters():
        parameter.requires_grad = True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def extra_inputs(query: str, alerts: list[dict], cosines: list[float]) -> torch.Tensor:
    """Feature rows (barcode, brand, model, cosine) for one query and its candidate alerts."""
    rows = [rf.feature_vector(query, alert) + [cosine] for alert, cosine in zip(alerts, cosines)]
    return torch.tensor(rows, dtype=torch.float32)


@torch.inference_mode()
def score(model: Reranker, query: str, alerts: list[dict], texts: list[str],
          cosines: list[float]) -> list[float]:
    """Scores of one query's candidates (alerts: barcodes/brand/model; texts: alert texts)."""
    if not alerts:
        return []
    return model([query] * len(alerts), texts, extra_inputs(query, alerts, cosines)).tolist()


def weights(model: Reranker) -> dict[str, float]:
    """The linear layer as {input name: weight} + bias, for reranker_config.json and MLflow."""
    values = model.combine.weight[0].tolist()
    return {**{name: round(v, 4) for name, v in zip(INPUTS, values)},
            "bias": round(model.combine.bias.item(), 4)}


def save(model: Reranker, out: Path, config: dict) -> None:
    """cross_encoder/ (model + tokenizer) and reranker_config.json (weights + settings)."""
    model.cross_encoder.save_pretrained(out / "cross_encoder")
    model.tokenizer.save_pretrained(out / "cross_encoder")
    config = {**config, "inputs": INPUTS, "weights": weights(model),
              "max_length": model.max_length}
    (out / "reranker_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def load(folder: Path) -> Reranker:
    """A saved re-ranker (save() output) for scoring."""
    config = json.loads((folder / "reranker_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(folder / "cross_encoder")
    cross_encoder = AutoModelForSequenceClassification.from_pretrained(folder / "cross_encoder")
    model = Reranker(cross_encoder, tokenizer, config["max_length"])
    with torch.no_grad():
        model.combine.weight[0] = torch.tensor([config["weights"][n] for n in INPUTS])
        model.combine.bias.fill_(config["weights"]["bias"])
    return model.eval()
