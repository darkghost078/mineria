"""Utilidades compartidas de la Práctica 2.

Contiene:
  * Carga de los 16 conjuntos de datos (UCI MLR + titanic e iris facilitados),
    devolviendo en cada DataFrame la columna 'target' y marcando los atributos
    nominales con dtype 'category'.
  * Constructor de preprocesado (imputación + escalado + one-hot) para usar dentro
    de Pipeline y evitar fuga de datos en la validación cruzada.
  * Tests estadísticos para comparación de clasificadores: Friedman, Iman-Davenport,
    Wilcoxon, Holm, Bonferroni-Dunn y Nemenyi, más gráficos de rangos medios y CD.

Los 4 scripts practica_2_*.py importan este módulo; todos deben estar en la misma carpeta.
"""

import os
from pathlib import Path

import matplotlib
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, studentized_range, wilcoxon, f as f_dist, chi2 as chi2_dist
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"
FIG_DIR = BASE_DIR / "figuras"
FIG_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42


def _read(name, filename, **kwargs):
    df = pd.read_csv(DATA_DIR / filename, **kwargs)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_datasets():
    """Devuelve dict name -> DataFrame con columna 'target' (etiquetas en texto).

    Los atributos nominales tienen dtype 'category'; el resto son numéricos.
    Se usan 16 datasets: 10 multiclase y 6 binarios (incluidos titanic e iris).
    """
    data = {}

    titanic = _read("titanic", "titanic.csv")
    titanic = titanic.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])
    titanic["target"] = titanic["Survived"].astype(str)
    titanic = titanic.drop(columns="Survived")
    for c in ["Pclass", "SibSp", "Parch", "Sex", "Embarked"]:
        titanic[c] = titanic[c].astype("category")
    data["titanic"] = titanic

    iris = _read("iris", "iris.csv")
    iris.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "target"]
    data["iris"] = iris

    bc = _read("breast-cancer", "breast-cancer.data", names=[
        "target", "age", "menopause", "tumor_size", "inv_nodes", "node_caps",
        "deg_malig", "breast", "breast_quad", "irradiat",
    ])
    for c in bc.columns.drop("target"):
        bc[c] = bc[c].astype("category")
    data["breast-cancer"] = bc

    vote = _read("vote", "vote.data", names=["target"] + [f"v{i}" for i in range(1, 17)], na_values="?")
    for c in vote.columns.drop("target"):
        vote[c] = vote[c].astype("category")
    data["vote"] = vote

    wdbc = _read("wdbc", "wdbc.data", names=["id", "target"] + [
        f"{p}_{m}" for p in ("mean", "se", "worst") for m in (
            "radius", "texture", "perimeter", "area", "smoothness",
            "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
        )
    ])
    wdbc["target"] = np.where(wdbc["target"] == "M", "M", "B")
    data["wdbc"] = wdbc.drop(columns="id")

    pima = _read("pima", "pima.csv", names=[
        "pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin",
        "bmi", "diabetes_pedigree", "age", "target",
    ])
    pima["target"] = pima["target"].astype(str)
    data["pima"] = pima

    hep = _read("hepatitis", "hepatitis.data", na_values="?", names=[
        "target", "age", "sex", "steroid", "antivirals", "fatigue", "malaise",
        "anorexia", "liver_big", "liver_firm", "spleen_palpable", "spiders",
        "ascites", "varices", "bilirubin", "alk_phosphate", "sgot", "albumin",
        "protime", "histology",
    ])
    hep["target"] = np.where(hep["target"] == 1, "die", "live")
    for c in ["sex", "steroid", "antivirals", "fatigue", "malaise", "anorexia",
              "liver_big", "liver_firm", "spleen_palpable", "spiders", "ascites",
              "varices", "histology"]:
        hep[c] = hep[c].astype("category")
    data["hepatitis"] = hep

    wine = _read("wine", "wine.data", names=["target"] + [f"f{i}" for i in range(1, 14)])
    data["wine"] = wine

    glass = _read("glass", "glass.data", names=["id"] + [f"f{i}" for i in range(1, 10)] + ["target"])
    glass["target"] = glass["target"].astype(str)
    data["glass"] = glass.drop(columns="id")

    zoo = _read("zoo", "zoo.data", names=["name"] + [f"f{i}" for i in range(1, 17)] + ["target"])
    zoo["target"] = zoo["target"].astype(str)
    for c in zoo.columns.drop(["name", "target"]):
        zoo[c] = zoo[c].astype("category")
    data["zoo"] = zoo.drop(columns="name")

    bal = _read("balance-scale", "balance-scale.data",
                names=["target", "LeftWeight", "LeftDistance", "RightWeight", "RightDistance"])
    data["balance-scale"] = bal

    car = _read("car", "car.data", names=[f"f{i}" for i in range(1, 7)] + ["target"])
    for c in car.columns.drop("target"):
        car[c] = car[c].astype("category")
    data["car"] = car

    cmc = _read("cmc", "cmc.data", names=[f"f{i}" for i in range(1, 10)] + ["target"])
    cmc["target"] = cmc["target"].astype(str)
    for c in ["f2", "f3", "f5", "f6", "f7", "f8", "f9"]:
        cmc[c] = cmc[c].astype("category")
    data["cmc"] = cmc

    derm = _read("dermatology", "dermatology.data",
                 names=[f"f{i}" for i in range(1, 35)] + ["target"], na_values="?")
    derm["target"] = derm["target"].astype(str)
    data["dermatology"] = derm

    yeast = _read("yeast", "yeast.data", sep=r"\s+",
                  names=["name"] + [f"f{i}" for i in range(1, 9)] + ["target"])
    data["yeast"] = yeast.drop(columns="name")

    seg = _read("segment", "segment.dat", sep=r"\s+",
                names=[f"f{i}" for i in range(1, 20)] + ["target"])
    seg["target"] = seg["target"].astype(str)
    data["segment"] = seg

    return data


def load_arcene():
    """Dataset ARCENE (UCI): 100 instancias, 10000 atributos, 2 clases (para el ejercicio 2.2.5)."""
    X = pd.read_csv(DATA_DIR / "arcene_train.data", sep=r"\s+", header=None)
    y = pd.read_csv(DATA_DIR / "arcene_train.labels", header=None)[0]
    X.columns = [f"f{i}" for i in range(X.shape[1])]
    return X, np.where(y > 0, "positive", "negative")


def split_xy(df):
    X = df.drop(columns="target").copy()
    y = df["target"].astype(str).to_numpy()
    return X, y


def make_preprocessor(X, scale_numeric=True):
    """ColumnTransformer: imputa y escala numéricos, imputa y codifica nominales."""
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols))
    return ColumnTransformer(transformers, remainder="drop")


def build_pipeline(X, estimator, scale_numeric=True):
    return Pipeline([
        ("prep", make_preprocessor(X, scale_numeric=scale_numeric)),
        ("model", estimator),
    ])


def n_splits_for(y, max_splits=10):
    """StratifiedKFold requiere al menos 'n_splits' ejemplos por clase."""
    return min(max_splits, int(pd.Series(y).value_counts().min()))


def evaluate_cv(X, y, estimator_fn, n_splits=10, scoring=("accuracy", "f1_macro"), scale_numeric=True):
    """Validación cruzada estratificada; devuelve dict de medias y desviaciones."""
    k = n_splits_for(y, n_splits)
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE)
    pipe = build_pipeline(X, estimator_fn(), scale_numeric=scale_numeric)
    res = cross_validate(pipe, X, y, cv=cv, scoring=list(scoring), n_jobs=-1, error_score="raise")
    out = {"n_splits": k}
    for s in scoring:
        out[s] = float(np.mean(res[f"test_{s}"]))
        out[s + "_std"] = float(np.std(res[f"test_{s}"]))
    return out


def friedman_test(acc_matrix):
    """acc_matrix: array (N datasets, k métodos) con accuracies (mayor = mejor).

    Devuelve chi2, p_value, F (Iman-Davenport), p_id, mean_ranks y rank_matrix.
    """
    A = np.asarray(acc_matrix, dtype=float)
    N, k = A.shape
    ranks = rankdata(-A, axis=1)
    R = ranks.sum(axis=0)
    chi2 = (12.0 / (N * k * (k + 1))) * np.sum((R - N * (k + 1) / 2.0) ** 2)
    p_chi2 = chi2_dist.sf(chi2, k - 1)
    F_id = ((N - 1) * chi2) / (N * (k - 1) - chi2)
    p_id = f_dist.sf(F_id, k - 1, (k - 1) * (N - 1))
    return {"chi2": chi2, "p_value": p_chi2, "F_id": F_id, "p_id": p_id,
            "mean_ranks": R / N, "rank_matrix": ranks, "rank_sums": R, "N": N, "k": k}


def wilcoxon_test(a, b):
    """Wilcoxon signed-rank two-sided sobre accuracies de dos algoritmos en N problemas."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    nz = d[d != 0]
    if len(nz) == 0:
        return {"statistic": 0.0, "p_value": 1.0, "R_plus": 0.0, "R_minus": 0.0,
                "n_effective": 0, "wins_a": 0, "wins_b": 0, "ties": len(d)}
    ranks = rankdata(np.abs(nz))
    R_plus = float(ranks[nz > 0].sum())
    R_minus = float(ranks[nz < 0].sum())
    res = wilcoxon(d, alternative="two-sided", zero_method="wilcox")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue),
            "R_plus": R_plus, "R_minus": R_minus, "n_effective": len(nz),
            "wins_a": int((d > 0).sum()), "wins_b": int((d < 0).sum()), "ties": int((d == 0).sum())}


def holm_adjust(pvals):
    """Ajuste step-down de Holm; devuelve p-values ajustados en el orden original."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[order]))
    adj = np.empty(m)
    adj[order] = adj_sorted
    return adj


def nemenyi_critical_difference(k, N, alpha=0.05):
    """CD del test de Nemenyi / Bonferroni-Dunn (Demsar 2006, tabla 5)."""
    q_alpha = studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0)
    return q_alpha, q_alpha * np.sqrt(k * (k + 1) / (6.0 * N))


def nemenyi_pvalues(mean_ranks, k, N):
    """p-values ajustados por parejas según Nemenyi (studentized range)."""
    out = pd.DataFrame(np.eye(k), index=range(k), columns=range(k))
    for i in range(k):
        for j in range(i + 1, k):
            q = abs(mean_ranks[i] - mean_ranks[j]) / np.sqrt(k * (k + 1) / (6.0 * N))
            p = studentized_range.sf(q * np.sqrt(2.0), k, np.inf)
            out.iloc[i, j] = out.iloc[j, i] = min(1.0, float(p))
    return out


def plot_mean_ranks(mean_ranks, labels, title, filename, cd=None):
    """Gráfico de barras de rangos medios (menor es mejor) + opcional diagrama CD."""
    order = np.argsort(mean_ranks)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5),
                                   gridspec_kw={"height_ratios": [3, 1.3]})
    colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))
    ax1.barh(range(len(labels)), mean_ranks[order], color=colors[order])
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels([labels[i] for i in order])
    ax1.invert_yaxis()
    ax1.set_xlabel("Rango medio de Friedman (menor = mejor)")
    ax1.set_title(title)
    for i, idx in enumerate(order):
        ax1.text(mean_ranks[idx] + 0.03, i, f"{mean_ranks[idx]:.2f}", va="center", fontsize=9)
    ax1.set_xlim(1, max(mean_ranks) + 0.6)
    ax1.grid(axis="x", alpha=0.3)

    sorted_names = [labels[i] for i in order]
    sorted_ranks = mean_ranks[order]
    k = len(labels)
    for i in range(k):
        group = [i]
        for j in range(i + 1, k):
            if cd is None or (sorted_ranks[j] - sorted_ranks[i]) <= cd:
                group.append(j)
        if len(group) > 1:
            ax2.plot([sorted_ranks[g] for g in group], [i] * len(group),
                     color="black", linewidth=2.5, solid_capstyle="round")
    ax2.scatter(sorted_ranks, range(k), color=colors[order], zorder=3, s=45)
    ax2.set_yticks(range(k))
    ax2.set_yticklabels(sorted_names)
    ax2.invert_yaxis()
    ax2.set_xlabel("Grupos conectados no difieren significativamente"
                   + (f" (CD = {cd:.3f})" if cd is not None else ""))
    ax2.set_xlim(min(sorted_ranks) - 0.3, max(sorted_ranks) + 0.3)
    ax2.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=120, bbox_inches="tight")
    plt.close(fig)
