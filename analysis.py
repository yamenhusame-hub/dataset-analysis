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
