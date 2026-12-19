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
