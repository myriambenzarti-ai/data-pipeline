from unittest import result

import pandas as pd
import numpy as np
from cleaning import remove_missing, remove_outliers, normalize, run_pipeline

def test_remove_missing():
    df = pd.DataFrame({"amount": [100, None, 300, None, 500]})
    result = remove_missing(df)
    # comportement : plus aucune valeur manquante, quelle que soit leur nombre
    assert result.isnull().sum().sum() == 0
    assert len(result) == df["amount"].notna().sum()

def test_remove_outliers():
    df = pd.DataFrame({"amount": [100, 110, 105, 95, 10000]})
    q1 = df["amount"].quantile(0.25)
    q3 = df["amount"].quantile(0.75)
    iqr = q3 - q1
    result = remove_outliers(df, "amount")
    # comportement : aucune valeur en dehors des bornes IQR
    assert result["amount"].max() <= q3 + 1.5 * iqr
    assert result["amount"].min() >= q1 - 1.5 * iqr

def test_normalize():
    df = pd.DataFrame({"amount": [100, 200, 300, 400, 500]})
    result = normalize(df, "amount")
    # comportement : moyenne ~0 et écart-type ~1, quelle que soit l'échelle d'origine
    assert abs(result["amount"].mean()) < 0.01
    assert abs(result["amount"].std(ddof=0) - 1) < 0.01

def test_run_pipeline_no_missing():
    df = pd.DataFrame({"amount": [100, None, 300, 10000, 500, 200]})
    result = run_pipeline(df, "amount")
    # comportement : plus de valeurs manquantes après pipeline
    assert result.isnull().sum().sum() == 0

def test_run_pipeline_normalized():
    df = pd.DataFrame({"amount": [100, None, 300, 10000, 500, 200]})
    result = run_pipeline(df, "amount")
    # comportement : données normalisées quelle que soit l'échelle
    assert abs(result["amount"].mean()) < 0.01
    assert abs(result["amount"].std(ddof=0) - 1) < 0.01

def test_run_pipeline_empty():
    df = pd.DataFrame({"amount": []})
    result = run_pipeline(df, "amount")
    # comportement : un dataset vide reste vide
    assert len(result) == 0