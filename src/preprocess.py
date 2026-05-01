# ==============================
# DATA PREPROCESSING
# ==============================

import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data(path):
    return pd.read_csv(path)

def clean_data(df):
    df = df.dropna()
    return df

def encode_data(df):
    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col])
    return df

def split_features(df):
    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    return X, y