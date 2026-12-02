"""PCA on employee HR data: from 12 noisy columns to 2 named components.

Usage:
    python pca_employee.py path/to/Employee_data.xlsx

Steps:
    1. Baseline PCA on all variables (numeric scaled, categoricals one-hot).
    2. Diagnose: explained variance, eigenvalues, communalities, outliers.
    3. Refined PCA: drop low-communality variables and the main outlier.
    4. Varimax rotation to make the components easy to name.
"""
import sys

import numpy as np
import pandas as pd
from factor_analyzer import Rotator
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder, StandardScaler

pd.set_option("display.float_format", "{:.3f}".format)


def loadings_table(pca, columns, k):
    names = [f"PC{i + 1}" for i in range(k)]
    return pd.DataFrame(pca.components_[:k].T, index=columns, columns=names)


def report(title, pca, columns, k):
    cum = np.cumsum(pca.explained_variance_ratio_)
    print(f"\n=== {title} ===")
    for i, (ev, r, c) in enumerate(zip(pca.explained_variance_, pca.explained_variance_ratio_, cum), 1):
        print(f"PC{i:<2} eigenvalue {ev:5.2f}  explained {r:5.1%}  cumulative {c:5.1%}")
    load = loadings_table(pca, columns, k)
    print(f"\nCommunalities with {k} components:")
    print(load.pow(2).sum(axis=1).sort_values(ascending=False).to_string())
    return load


def varimax(load):
    rotated = Rotator(method="varimax").fit_transform(load.values)
    return pd.DataFrame(rotated, index=load.index, columns=load.columns)


def main(path):
    df = pd.read_excel(path, index_col=0).drop(columns=["bdate"])
    df["age"] = df["age"].fillna(df["age"].mean())

    # 1. Baseline: every variable
    num = df.select_dtypes(include=np.number).columns.tolist()
    cat = df.select_dtypes(exclude=np.number).columns.tolist()
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    X = prep.fit_transform(df)
    cols = num + prep.named_transformers_["cat"].get_feature_names_out(cat).tolist()
    base = PCA().fit(X)
    report("Baseline PCA, 12 columns", base, cols, k=2)

    # 2. Outlier on the first two components
    scores = pd.DataFrame(base.transform(X)[:, :2], index=df.index, columns=["PC1", "PC2"])
    outlier = scores["PC1"].idxmax()
    print(f"\nLargest outlier on PC1: employee {outlier}")
    print(df.loc[outlier].to_string())

    # 3. Refined: keep variables with real communality, drop the outlier
    keep = ["educ", "salary", "salbegin", "prevexp", "age"]
    df2 = df.drop(index=outlier)[keep]
    X2 = StandardScaler().fit_transform(df2)
    refined = PCA().fit(X2)
    k = int(np.argmax(np.cumsum(refined.explained_variance_ratio_) >= 0.80) + 1)
    load2 = report("Refined PCA, 5 variables, outlier removed", refined, keep, k)

    # 4. Varimax rotation
    rot = varimax(load2)
    print("\nVarimax loadings (|loading| > 0.25 shown):")
    print(rot.where(rot.abs() > 0.25, "").to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Employee_data.xlsx")
