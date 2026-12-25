import numpy as np
import pandas as pd

cols = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]
df = pd.read_csv("data/heart_disease.csv.data", header=None, names=cols, na_values="?")
print(df.head())
print(df.shape)
print(df.dtypes)
print(df.isna().sum())

df["ca"] = df["ca"].fillna(df["ca"].median())
df["thal"] = df["thal"].fillna(df["thal"].mode()[0])

print(df.loc[0:4, ["age", "chol", "target"]])
print(df.iloc[0:5, 0:4])

filtered_df = df[(df["age"] > 55) & (df["chol"] >= 240)]
print("Filtered rows:", len(filtered_df))

df["age_plus_chol_scaled"] = df["age"] + (df["chol"] / 10.0)

top5_df = df.sort_values(by="age_plus_chol_scaled", ascending=False).head(5)
print(top5_df[["age", "chol", "age_plus_chol_scaled"]])

grouped_stats = df.groupby("target")["chol"].agg(["mean", "count"])
print(grouped_stats)

arr = df[["age", "chol", "thalach"]].to_numpy()
print("NumPy shape:", arr.shape)
print("NumPy dtype:", arr.dtype)

chol_arr = df["chol"].to_numpy(dtype=float)
print("chol mean:", np.mean(chol_arr))
print("chol median:", np.median(chol_arr))
print("chol std (ddof=0):", np.std(chol_arr, ddof=0))
print("chol std (ddof=1):", np.std(chol_arr, ddof=1))
print("chol min:", np.min(chol_arr))
print("chol max:", np.max(chol_arr))
print("chol percentiles (25, 50, 75):", np.percentile(chol_arr, [25, 50, 75]))

norm_chol = (chol_arr - np.mean(chol_arr)) / np.std(chol_arr, ddof=1)
print("normalized chol first 5:", norm_chol[:5])

high_chol_mask = chol_arr >= 240
print("high chol count:", np.sum(high_chol_mask))
print("high chol mean age:", np.mean(df["age"].to_numpy(dtype=float)[high_chol_mask]))

max_chol_idx = int(np.argmax(chol_arr))
print("max chol index:", max_chol_idx, "value:", chol_arr[max_chol_idx])
chol_labels = np.where(chol_arr >= 240, "high", "normal")
print("chol labels first 5:", chol_labels[:5])

summary_df = df.groupby("target")["chol"].agg(["mean", "max", "count"])
summary_df.to_csv("results/summary.csv")
print("Saved results/summary.csv")
print(summary_df)

chol_series = df["chol"]
df["chol_zscore"] = (chol_series - chol_series.mean()) / chol_series.std()
print("chol_zscore first 5:", df["chol_zscore"].head().to_numpy())

# wrong_col_test
