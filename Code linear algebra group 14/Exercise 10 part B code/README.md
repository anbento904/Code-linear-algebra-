# Problem 10 — Cinderella Tales

Linear Algebra Project: Gramian Matrix and Fiedler Vector Clustering.

## Files
- [Input CSV](cinderellastories.csv) — 31 stories, 33 binary features, and two metadata rows.
- [Python solution](problem10.py) — reads the CSV and solves parts (a)–(d).
- [Standalone solution](problem10_manual_matrix.py) — includes the entire 31 × 33 matrix; no CSV or pandas required.
- [Output](results.txt) — complete numerical results.

## Run locally
```bash
pip install -r requirements.txt
python problem10.py
```

Alternatively: `python problem10_manual_matrix.py` (NumPy only).

## Read directly from GitHub
After uploading this folder as `problem10/` on the `main` branch of the repository cited in the report, the anticipated raw URL is:

```bash
python problem10.py https://raw.githubusercontent.com/anbento904/Code-linear-algebra-/main/problem10/cinderellastories.csv
```

Use the actual URL copied from the CSV's Raw button if the repository, branch or path differs. The repository must allow access to the raw file.

## Results
- Data matrix M: 31 × 33
- Tale-tale Gramian: 31 × 31; feature-feature Gramian: 33 × 33
- S11 = 5, S12 = 3
- Fiedler eigenvalue ≈ 111.134674
- Sign-based partition: Rhodopis (Egypt) versus the remaining 30 stories.

The eigenvector sign is chosen to match the convention in the report.
