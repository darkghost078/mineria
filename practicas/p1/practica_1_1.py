import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
DATA_DIR = Path(__file__).resolve().parent / "datasets"

def load_datasets():
    data = {}

    iris_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width", "class"]
    iris = pd.read_csv(DATA_DIR / "iris.csv", names=iris_cols, skip_blank_lines=True)
    iris["target"] = pd.Categorical(iris["class"]).codes
    data["iris"] = iris.drop(columns="class")

    wine_cols = [
        "class", "alcohol", "malic_acid", "ash", "alkalinity_of_ash", "magnesium",
        "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins",
        "color_intensity", "hue", "od280_od315", "proline",
    ]
    wine = pd.read_csv(DATA_DIR / "wine.data", names=wine_cols)
    wine["target"] = wine["class"]
    data["wine"] = wine.drop(columns="class")

    measures = [
        "radius", "texture", "perimeter", "area", "smoothness", "compactness",
        "concavity", "concave_points", "symmetry", "fractal_dimension",
    ]
    wdbc_cols = ["id", "diagnosis"] + [
        f"{prefix}_{m}" for prefix in ("mean", "se", "worst") for m in measures
    ]
    wdbc = pd.read_csv(DATA_DIR / "wdbc.data", names=wdbc_cols)
    wdbc["target"] = (wdbc["diagnosis"] == "M").astype(int)
    data["wdbc"] = wdbc.drop(columns=["id", "diagnosis"])

    pima_cols = [
        "pregnancies", "glucose", "blood_pressure", "skin_thickness",
        "insulin", "bmi", "diabetes_pedigree", "age", "class",
    ]
    pima = pd.read_csv(DATA_DIR / "pima.csv", names=pima_cols)
    pima["target"] = pima["class"]
    data["pima"] = pima.drop(columns="class")

    hep_cols = [
        "class", "age", "sex", "steroid", "antivirals", "fatigue", "malaise",
        "anorexia", "liver_big", "liver_firm", "spleen_palpable", "spiders",
        "ascites", "varices", "bilirubin", "alk_phosphate", "sgot", "albumin",
        "protime", "histology",
    ]
    hep = pd.read_csv(DATA_DIR / "hepatitis.data", names=hep_cols, na_values="?")
    hep["target"] = (hep["class"] == 1).astype(int)
    data["hepatitis"] = hep.drop(columns="class")

    return data

def split_xy(df):
    X = df.drop(columns="target").astype(float)
    y = df["target"].astype(int).to_numpy()
    return X, y

def make_tree():
    return DecisionTreeClassifier(random_state=RANDOM_STATE)

def make_knn():
    return KNeighborsClassifier(n_neighbors=5)

def cv_error(pipeline, X, y, n_splits=5):
    n_splits = min(n_splits, int(pd.Series(y).value_counts().min()))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=1)
    return 1.0 - scores.mean(), scores.std()

def header(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

def show_table(rows, columns):
    print(pd.DataFrame(rows, columns=columns).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

def main():
    datasets = load_datasets()

    header("EJERCICIO 1: Conjuntos de datos obtenidos (UCI Machine Learning Repository)")
    rows = []
    for name, df in datasets.items():
        rows.append({
            "dataset": name,
            "instancias": len(df),
            "atributos": df.shape[1] - 1,
            "clases": df["target"].nunique(),
            "valores_perdidos": int(df.drop(columns="target").isna().sum().sum()),
            "clase_minoria": int(df["target"].value_counts().min()),
        })
    show_table(rows, ["dataset", "instancias", "atributos", "clases", "valores_perdidos", "clase_minoria"])

    header("EJERCICIO 2: Error sobre los datos originales (sin transformar)")

    def base_steps():
        return [("imputer", SimpleImputer(strategy="mean"))]

    rows = []
    for name, df in datasets.items():
        X, y = split_xy(df)
        tree_err, tree_std = cv_error(Pipeline(base_steps() + [("model", make_tree())]), X, y)
        knn_err, knn_std = cv_error(Pipeline(base_steps() + [("model", make_knn())]), X, y)
        rows.append({
            "dataset": name,
            "arbol_error": tree_err, "arbol_std": tree_std,
            "knn_error": knn_err, "knn_std": knn_std,
        })
    show_table(rows, ["dataset", "arbol_error", "arbol_std", "knn_error", "knn_std"])

    header("EJERCICIO 3: Efecto de la normalización y la estandarización")
    rows = []
    for name, df in datasets.items():
        X, y = split_xy(df)
        for label, scaler in [("original", None), ("MinMax [0,1]", MinMaxScaler()),
                              ("Standard (z)", StandardScaler())]:
            steps = base_steps() + ([("scaler", scaler)] if scaler is not None else [])
            tree_err, _ = cv_error(Pipeline(steps + [("model", make_tree())]), X, y)
            knn_err, _ = cv_error(Pipeline(steps + [("model", make_knn())]), X, y)
            rows.append({"dataset": name, "transformación": label,
                         "arbol_error": tree_err, "knn_error": knn_err})
    show_table(rows, ["dataset", "transformación", "arbol_error", "knn_error"])

    header("EJERCICIO 4: Efecto del PCA en función del número de componentes retenidas")
    for name, df in datasets.items():
        X, y = split_xy(df)
        max_comp = min(X.shape[1], X.shape[0])
        candidates = [1, 2, 3, 5, 8, 10, 15, 20, max_comp]
        comps = sorted({c for c in candidates if 1 <= c <= max_comp})
        rows = []
        for k in comps:
            steps = base_steps() + [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=k, random_state=RANDOM_STATE)),
            ]
            tree_err, _ = cv_error(Pipeline(steps + [("model", make_tree())]), X, y)
            knn_err, _ = cv_error(Pipeline(steps + [("model", make_knn())]), X, y)
            rows.append({"componentes": k, "arbol_error": tree_err, "knn_error": knn_err})

        for var in (0.90, 0.95):
            steps = base_steps() + [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=var, random_state=RANDOM_STATE)),
            ]
            tree_err, _ = cv_error(Pipeline(steps + [("model", make_tree())]), X, y)
            knn_err, _ = cv_error(Pipeline(steps + [("model", make_knn())]), X, y)
            rows.append({"componentes": f"{var:.0%} var", "arbol_error": tree_err, "knn_error": knn_err})
        print(f"\n--- {name} ({X.shape[1]} atributos) ---")
        show_table(rows, ["componentes", "arbol_error", "knn_error"])

    header("EJERCICIO 5: Muestreo del 10% sin reemplazamiento: aleatorio vs estratificado")
    print("Protocolo: 30 repeticiones; el 10% muestreado se usa como entrenamiento y el 90%")
    print("restante como test. Se muestra error medio +/- desviación típica.\n")
    rows = []
    for name, df in datasets.items():
        X, y = split_xy(df)
        X_imp = pd.DataFrame(SimpleImputer(strategy="mean").fit_transform(X), columns=X.columns)
        n = len(y)
        true_prop = pd.Series(y).value_counts(normalize=True).sort_index().to_numpy()
        for strat in (False, True):
            tree_errs, knn_errs, deviations = [], [], []
            for rep in range(30):
                train_idx, test_idx = train_test_split(
                    np.arange(n), train_size=0.10, stratify=(y if strat else None),
                    random_state=RANDOM_STATE + rep,
                )
                deviations.append(
                    np.abs(pd.Series(y[train_idx]).value_counts(normalize=True)
                           .reindex(sorted(np.unique(y)), fill_value=0).to_numpy() - true_prop).sum() / 2
                )
                tree = Pipeline([("model", make_tree())]).fit(X_imp.iloc[train_idx], y[train_idx])
                knn = Pipeline([("model", make_knn())]).fit(X_imp.iloc[train_idx], y[train_idx])
                tree_errs.append(1 - accuracy_score(y[test_idx], tree.predict(X_imp.iloc[test_idx])))
                knn_errs.append(1 - accuracy_score(y[test_idx], knn.predict(X_imp.iloc[test_idx])))
            rows.append({
                "dataset": name,
                "muestreo": "estratificado" if strat else "aleatorio simple",
                "arbol_error": np.mean(tree_errs), "arbol_std": np.std(tree_errs),
                "knn_error": np.mean(knn_errs), "knn_std": np.std(knn_errs),
                "desviación_clases": np.mean(deviations),
            })
    show_table(rows, ["dataset", "muestreo", "arbol_error", "arbol_std",
                      "knn_error", "knn_std", "desviación_clases"])

    header("EJERCICIO 6: Imputación de valores perdidos (dataset hepatitis)")
    X, y = split_xy(datasets["hepatitis"])
    print(f"Valores perdidos: {int(X.isna().sum().sum())} de {X.size} celdas "
          f"({100 * X.isna().sum().sum() / X.size:.1f}%).")
    print("Atributos afectados:", ", ".join(f"{c} ({n})" for c, n in X.isna().sum()[lambda s: s > 0].items()))
    imputers = [
        ("solo completos (baseline)", "drop"),
        ("SimpleImputer(mean)", SimpleImputer(strategy="mean")),
        ("KNNImputer(k=5, distancia)", KNNImputer(n_neighbors=5, weights="distance")),
    ]
    rows = []
    for label, imp in imputers:
        if imp == "drop":
            mask = X.notna().all(axis=1)
            X_eval, y_eval = X[mask], y[mask.to_numpy()]
            steps = []
        else:
            X_eval, y_eval = X, y
            steps = ([("scaler_imp", StandardScaler())] if "KNN" in label else []) + [("imputer", imp)]
        tree_err, tree_std = cv_error(Pipeline(steps + [("model", make_tree())]), X_eval, y_eval)
        knn_err, knn_std = cv_error(Pipeline(steps + [("model", make_knn())]), X_eval, y_eval)
        rows.append({"imputación": label, "instancias": len(y_eval),
                     "arbol_error": tree_err, "arbol_std": tree_std,
                     "knn_error": knn_err, "knn_std": knn_std})
    show_table(rows, ["imputación", "instancias", "arbol_error", "arbol_std", "knn_error", "knn_std"])

    header("EJERCICIO 7 (*): Selección de características (dataset wdbc, 30 atributos)")
    X, y = split_xy(datasets["wdbc"])
    rows = []
    for method in ("SelectKBest(f_classif)", "RFE(LogisticRegression)"):
        for k in (3, 5, 10, 15, 20, 30):
            if method.startswith("SelectKBest"):
                selector = SelectKBest(f_classif, k=k)
                steps = [("selector", selector)]
            else:
                selector = RFE(LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
                               n_features_to_select=k)
                steps = [("scaler", StandardScaler()), ("selector", selector)]
            tree_err, _ = cv_error(Pipeline(steps + [("model", make_tree())]), X, y)
            knn_err, _ = cv_error(Pipeline(steps + [("model", make_knn())]), X, y)
            rows.append({"método": method, "k": k, "arbol_error": tree_err, "knn_error": knn_err})
    show_table(rows, ["método", "k", "arbol_error", "knn_error"])
    sel = SelectKBest(f_classif, k=10).fit(X, y)
    print("\nTop 10 atributos por f_classif:",
          ", ".join(X.columns[sel.get_support()]))
    rfe = RFE(LogisticRegression(max_iter=5000, random_state=RANDOM_STATE), n_features_to_select=10)
    rfe.fit(StandardScaler().fit_transform(X), y)
    print("Top 10 atributos por RFE:        ",
          ", ".join(X.columns[rfe.get_support()]))

    header("EJERCICIO 8: Discretización (KBinsDiscretizer)")
    warnings.filterwarnings("ignore", message="Bins whose width are too small")
    for name in ("iris", "wine", "pima"):
        X, y = split_xy(datasets[name])
        rows = []
        for label, disc in [("sin discretizar", None),
                            ("4 bins uniformes", KBinsDiscretizer(n_bins=4, strategy="uniform", encode="ordinal")),
                            ("4 bins cuantiles", KBinsDiscretizer(n_bins=4, strategy="quantile", encode="ordinal")),
                            ("8 bins cuantiles", KBinsDiscretizer(n_bins=8, strategy="quantile", encode="ordinal"))]:
            steps = ([("disc", disc)] if disc is not None else [])
            tree_err, _ = cv_error(Pipeline(steps + [("model", make_tree())]), X, y)
            knn_err, _ = cv_error(Pipeline(steps + [("model", make_knn())]), X, y)
            rows.append({"dataset": name, "discretización": label,
                         "arbol_error": tree_err, "knn_error": knn_err})
        show_table(rows, ["dataset", "discretización", "arbol_error", "knn_error"])
        print()

if __name__ == "__main__":
    main()
