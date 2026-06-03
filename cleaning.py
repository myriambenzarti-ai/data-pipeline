import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def remove_missing(df):
    return df.dropna()

def remove_outliers(df, column):
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    return df[(df[column] >= q1 - 1.5 * iqr) & (df[column] <= q3 + 1.5 * iqr)]

def normalize(df, column):
    scaler = StandardScaler()
    df = df.copy()
    df[column] = scaler.fit_transform(df[[column]])
    return df

def run_pipeline(df, column):
    if df.empty:
        return df
    df = remove_missing(df)
    df = remove_outliers(df, column)
    df = normalize(df, column)
    return df