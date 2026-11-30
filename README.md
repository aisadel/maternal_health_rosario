# Title 1 - Maternal Health Risk Prioritization Decision Support Dashboard (Rosario RHU)

Streamlit dashboard using clustering (K-Means) and classification (Decision Tree, Random Forest, Logistic Regression).
All data are SYNTHETIC (1,000 rows x 25 columns) - not real RHU records. Output is a screening aid, not a diagnosis.

## Files
| File | Purpose |
|---|---|
| `app.py` | The Streamlit dashboard (6 module tabs, sidebar filters/features) |
| `rules.py` | Attribute roles, priority score (0.5 / 0.3 / 0.2), tier cut-offs, risk markers, suggested actions |
| `generate_data.py` | Regenerates `data/maternal_rosario.csv` |
| `data/maternal_rosario.csv` | Synthetic dataset, 1,000 rows x 25 columns |
| `common.py` | CSV / PDF / small-group-suppression helpers |
| `requirements.txt` | Python packages |

## Run locally
```
pip install -r requirements.txt
python generate_data.py     # optional
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
Upload this folder to GitHub -> share.streamlit.io -> New app -> Main file path: `app.py`
(or `1_maternal_health_rosario/app.py` if the folder is inside a bigger repo).

## Screenshots
- Tab **5 Decision** = Wireframe 1 (capacity planner, purok heat grid, weekly visit calendar, action table)
- Tab **2 Mining** = Wireframe 2 (cluster validity, recall gauge, cluster profile table, leakage guard)
Label every screenshot "synthetic demonstration data".
