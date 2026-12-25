# Heart Disease Dataset Analysis

This project analyzes the UCI Heart Disease dataset (`data/heart_disease.csv.data`) using Python, Pandas, and NumPy with Git version control. Source: https://archive.ics.uci.edu/dataset/45/heart+disease. Run with `python analysis.py` after installing `pandas` and `numpy`. It covers missing-value cleaning, indexing, filtering, sorting, grouped summaries, and NumPy array statistics including `argmax`, `np.where`, and normalization. A key limitation is that the dataset only includes historical records and lacks longitudinal follow-up or external demographic coverage.

## Results
The grouped summary table in `results/summary.csv` reports the mean, maximum, and record count of cholesterol (`chol`) grouped by `target`. In addition, the `chol_zscore` column standardizes cholesterol values using NumPy/Pandas mean and standard deviation to highlight relative deviations.

Draft paragraph for review.
Edited on GitHub
