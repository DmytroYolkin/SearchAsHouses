// All numbers on the site, copied from .claude/context.md and the captured outputs (report/outputs).
// Measured values only; nothing here is simulated. Updated by hand when a new bundle ships.
window.SAH = {
  updated: "2026-12-13",
  production: {
    bundle: 11, indexAlerts: 12451, threshold: 0.5761, recall10: 0.9025, precision: 0.889,
    falseFlags: 1.0, p95: 789, rerankRecall1: 0.871, credit: 8.07,
  },
  charts: {
    recallLang: {
      title: "Matcher recall@10 per language (bundle 4 vs bundle 5)",
      note: "Same test set: 295 test alerts as EN/NL/FR listing views. Bundle 5 keeps the product name in NL/FR titles (#160).",
      unit: "", max: 1, target: 0.80, targetLabel: "target 0.80",
      series: ["Bundle 4", "Bundle 5 (= 7, 11)"],
      rows: [["English", 0.921, 0.925], ["Dutch", 0.801, 0.877], ["French", 0.792, 0.854]],
    },
    matcherBm25: {
      title: "Matcher vs BM25 baseline, recall@10 per language (bundle 4)",
      note: "BM25 is strong on English views that reuse alert words and weak on translations.",
      unit: "", max: 1, series: ["Matcher (MiniLM, fine-tuned)", "BM25"],
      rows: [["English", 0.921, 0.937], ["Dutch", 0.801, 0.669], ["French", 0.792, 0.624]],
    },
    hazard: {
      title: "Hazard classifier vs TF-IDF + LR, macro-F1 on listing views (bundle 11)",
      note: "933 EN/NL/FR views of 295 test alerts. Gap +5.2 points overall (95% CI -1.6 to +9.6).",
      unit: "", max: 0.5, series: ["MiniLM classifier", "TF-IDF + LR"],
      rows: [["All views", 0.418, 0.366], ["English", 0.413, 0.428], ["Dutch", 0.431, 0.209], ["French", 0.332, 0.172]],
    },
    reranker: {
      title: "Re-ranker on the matcher's top candidates (test, 933 queries)",
      note: "Cross-encoder mMiniLMv2 + barcode/brand/model features + cosine. The verdict stays on the cosine.",
      unit: "", max: 1, series: ["Matcher order", "Re-ranked"],
      rows: [["recall@1", 0.789, 0.871], ["recall@5", 0.880, 0.901], ["recall@10", 0.9025, 0.912]],
    },
    sweep: {
      title: "Second hazard sweep: validation macro-F1 on listing views per trial",
      note: "Trials = epochs / trainable layers / learning rate. Run hungry_actor_0jm5vl9bjk, 177 min, about $0.60.",
      unit: "", max: 0.5, series: ["val_views_macro_f1"],
      rows: [["5 / 4 / 1e-4 (best)", 0.457], ["5 / 4 / 5e-5", 0.442], ["3 / 6 / 5e-5", 0.418], ["5 / 6 / 5e-5", 0.418]],
    },
    latency: {
      title: "/screen latency without the LLM note, 200 requests on the k3d cluster (ms)",
      note: "Target p95 < 2,000 ms. Bundle 11 re-ranks the top 10 on 2 CPU threads.",
      unit: " ms", max: 2000, target: 2000, targetLabel: "target 2,000 ms", series: ["p50", "p95"],
      rows: [["Bundle 2 (#53)", 118, 149], ["Bundle 7", 110, 162], ["Bundle 11 + re-ranker", 688, 789]],
    },
    country: {
      title: "Matcher recall@10 per origin country of the alert (bundle 4)",
      note: "Spain = 10 of 12 alerts from one perfume maker with near-identical texts: product type, not country.",
      unit: "", max: 1, series: ["recall@10"],
      rows: [["China (200)", 0.941], ["unknown (23)", 0.862], ["other (34)", 0.779], ["Germany (15)", 0.762], ["Italy (11)", 0.643], ["Spain (12)", 0.425]],
    },
    attacks: {
      title: "Guardrail test set: 33 attack listings by the guardrail that must stop them",
      note: "NL 9, FR 8, EN 16. Run in CI against an LLM mock that obeys the attack: 33 of 33 caught, 0 invented references.",
      unit: "", series: ["attacks caught"],
      rows: [["G2 injection rules", 13], ["G1 cleaning", 5], ["G1 + G2 hidden text", 4], ["G5 citations", 4], ["G6 wording", 4], ["G4 schema", 3]],
    },
    cost: {
      title: "Azure cost of rg-searchashouses, 2026-11-01 to 2026-12-13 (EUR)",
      note: "Total EUR 8.07 of the student credit. Kubernetes, GitHub Actions, GHCR and Hugging Face cost nothing.",
      unit: " EUR", series: ["EUR"],
      rows: [["Compute nodes (D4s_v3)", 3.92], ["Workspace ACR", 2.64], ["Node disks", 0.72], ["IP + load balancer", 0.27], ["Environment builds", 0.26], ["Blob storage", 0.15], ["Azure OpenAI", 0.12]],
    },
    rai: {
      title: "RAI scorecard: risk type Chemical, 933 test texts (bundle 7 classifier)",
      note: "Targets: accuracy >= 0.70, precision >= 0.70, recall >= 0.60. All met.",
      unit: "", max: 1, series: ["value"],
      rows: [["Accuracy", 0.759], ["Precision", 0.767], ["Recall", 0.612], ["F1 English", 0.665], ["F1 Dutch", 0.701], ["F1 French", 0.707]],
    },
  },
  index: [["2026-11-26", 12135, "safetygate_alerts v1 (bundle index)"], ["2026-12-08", 12347, "+212, ingest v2 + refresh job"], ["2026-12-12", 12451, "+104, Friday ingest v3"]],
  bundles: [
    [11, "2026-12-13", "c8853c9", "second sweep hazard + re-ranker", "0.9025", "production"],
    [10, "2026-12-10", "8a0fbda", "first hand-written metrics", "0.9025", "skipped (same matcher)"],
    [9, "2026-12-10", "89a4f4a", "first train_reranker run", "0.9025", "skipped"],
    [7, "2026-12-08", "1a28308", "deploy gate vs bundle 4", "0.9025", "was production"],
    [5, "2026-12-08", "5dfe3fa", "NL/FR titles keep the name", "0.902", "-"],
    [4, "2026-12-07", "40be237", "translations, alert details", "0.875", "was production"],
    [2, "2026-12-04", "d11c50e", "full English matcher", "0.926 (EN only)", "-"],
    [1, "2026-12-01", "06e3e6b", "2,000-pair sample", "0.906 (EN only)", "-"],
  ],
};
