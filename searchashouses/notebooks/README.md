# notebooks

Exploration notebooks; they are the source for the components. Commands run from `searchashouses/`.

Install: `pip install -r notebooks/requirements.txt` (pandas, matplotlib, nbconvert, nbformat, ipykernel).
Run: `jupyter nbconvert --to notebook --execute notebooks/<name>.ipynb`.

| Notebook | What it shows | Issue |
|---|---|---|
| `01_explore_alerts.ipynb` | `safetygate_alerts:1`: time range, empty fields, categories, risk types, risk levels, motor vehicles, countries, barcodes, duplicates, text lengths, and the cleaning list for `validate_alerts` (#19) | #17 |
| `02_hazard_research.ipynb` + `hazard_research.py` | Hazard classifier vs TF-IDF + LR: 5 rolling time folds on alert texts (level: +0.2 points), hybrid, F1 per label, error analysis, and fold 0's EN/NL/FR listing views (MiniLM +7.4, NL/FR +13.7); bootstrap intervals; the model and target decision. `hazard_research.py` trains the fold models on the laptop (no Azure) and saves probabilities only (`hazard_research/fold<k>.json`, `views0.json`) | #113 |

The notebooks are saved with their outputs, so they can be read on GitHub without running them.
