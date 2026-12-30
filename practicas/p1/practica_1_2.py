import os
from pathlib import Path

import matplotlib
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pandas.plotting import parallel_coordinates, scatter_matrix
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import MinMaxScaler, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"
FIG_DIR = BASE_DIR / "figuras"
FIG_DIR.mkdir(exist_ok=True)

PALETTE = "tab10"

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

def prepare(df):
    clean = df.dropna().reset_index(drop=True)
    X = clean.drop(columns="target")
    y = clean["target"]
    X_std = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=X.index)
    out = X_std.copy()
    out["target"] = y
    return out, len(df) - len(clean)

def top_features(X, y, k=6):
    if X.shape[1] <= k:
        return list(X.columns)
    scores, _ = f_classif(X, y)
    return list(X.columns[np.argsort(scores)[::-1][:k]])

def save_show(fig, filename):
    fig.savefig(FIG_DIR / filename, dpi=120, bbox_inches="tight")
    plt.close(fig)

def header(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

def main():
    raw = load_datasets()
    datasets = {}
    header("EJERCICIO 1: Conjuntos de datos y transformación previa")
    rows = []
    for name, df in raw.items():
        clean, dropped = prepare(df)
        datasets[name] = clean
        rows.append({"dataset": name, "instancias_totales": len(df),
                     "filas_eliminadas_NaN": dropped, "instancias_usadas": len(clean),
                     "atributos": clean.shape[1] - 1, "clases": clean["target"].nunique()})
    print(pd.DataFrame(rows).to_string(index=False))

    header("EJERCICIO 2: Box plots (por dataset y por clases)")
    for name, df in datasets.items():
        X = df.drop(columns="target")
        fig, ax = plt.subplots(figsize=(12, max(5, 0.28 * X.shape[1])))
        sns.boxplot(data=X, orient="h", ax=ax, color="#4c72b0", linewidth=0.8, fliersize=3)
        ax.set_title(f"Box plot de atributos estandarizados — {name}")
        ax.set_xlabel("Valor estandarizado (z)")
        fig.tight_layout()
        save_show(fig, f"boxplot_{name}.png")

    for name in ("iris", "wine"):
        df = datasets[name]
        X = df.drop(columns="target")
        fig, axes = plt.subplots(2, 2, figsize=(13, 9)) if name == "iris" else plt.subplots(3, 2, figsize=(13, 12))
        for ax, col in zip(axes.flat, X.columns):
            sns.boxplot(data=df, x="target", y=col, hue="target", legend=False,
                        ax=ax, palette=PALETTE, width=0.6)
            ax.set_title(col)
            ax.set_xlabel("clase")
        fig.suptitle(f"Box plots por clase — {name}", fontsize=14)
        fig.tight_layout()
        save_show(fig, f"boxplot_por_clase_{name}.png")

    header("EJERCICIO 3: Scatter plot matricial")
    for name, df in datasets.items():
        cols = top_features(df.drop(columns="target"), df["target"], k=6)
        sub = df[cols + ["target"]]
        color = [plt.cm.tab10(int(c) % 10) for c in df["target"]]
        n = len(cols)
        axes = scatter_matrix(sub[cols], figsize=(2.6 * n, 2.6 * n), diagonal="hist",
                              alpha=0.7, s=18, color=color, hist_kwds={"bins": 20})
        fig = axes[0, 0].figure
        for ax in axes.flat:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontsize(7)
        fig.suptitle(f"Matriz de dispersión — {name} (colores por clase)", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        save_show(fig, f"scatter_matrix_{name}.png")
        if len(cols) < df.shape[1] - 1:
            print(f"  {name}: se muestran las 6 variables más informativas de {df.shape[1] - 1} "
                  f"para mantener legible la matriz: {', '.join(cols)}")

    header("EJERCICIO 4: Mapa de calor de la correlación entre variables")
    for name, df in datasets.items():
        X = df.drop(columns="target")
        corr = X.corr()
        fig, ax = plt.subplots(figsize=(max(7, 0.45 * X.shape[1]), max(6, 0.42 * X.shape[1])))
        sns.heatmap(corr, annot=(X.shape[1] <= 10), fmt=".2f", cmap="coolwarm",
                    vmin=-1, vmax=1, square=True, linewidths=0.3,
                    cbar_kws={"shrink": 0.8}, ax=ax)
        ax.set_title(f"Correlación entre variables — {name}")
        fig.tight_layout()
        save_show(fig, f"corr_variables_{name}.png")

    header("EJERCICIO 5: Mapa de calor de la correlación entre instancias (datos traspuestos)")
    max_inst = 60
    for name, df in datasets.items():
        X = df.drop(columns="target")

        order = np.argsort(df["target"].to_numpy(), kind="stable")[:max_inst]
        sub = X.iloc[order]
        corr_inst = pd.DataFrame(np.corrcoef(sub.to_numpy()), index=sub.index, columns=sub.index)
        fig, ax = plt.subplots(figsize=(9, 8))
        sns.heatmap(corr_inst, cmap="coolwarm", vmin=-1, vmax=1, square=True,
                    cbar_kws={"shrink": 0.8}, ax=ax, rasterized=True)
        ax.set_title(f"Correlación entre instancias (primeras {len(sub)} ordenadas por clase) — {name}")
        ax.set_xlabel("instancia")
        ax.set_ylabel("instancia")
        fig.tight_layout()
        save_show(fig, f"corr_instancias_{name}.png")

    header("EJERCICIO 6 (*): Correlaciones separadas por clases")
    for name in ("iris", "wine", "pima"):
        df = datasets[name]
        X = df.drop(columns="target")
        clases = sorted(df["target"].unique())
        fig, axes = plt.subplots(1, len(clases), figsize=(6.2 * len(clases), 5.5))
        axes = np.atleast_1d(axes)
        for ax, c in zip(axes, clases):
            corr_c = X[df["target"] == c].corr()
            sns.heatmap(corr_c, annot=(X.shape[1] <= 8), fmt=".2f", cmap="coolwarm",
                        vmin=-1, vmax=1, square=True, linewidths=0.3, ax=ax,
                        cbar=(c == clases[-1]))
            ax.set_title(f"{name} — clase {c}")
        fig.tight_layout()
        save_show(fig, f"corr_variables_por_clase_{name}.png")
        values = X.to_numpy()
        corr_all = np.corrcoef(values)
        y = df["target"].to_numpy()
        within, between = [], []
        for i in range(len(y)):
            for j in range(i + 1, len(y)):
                (within if y[i] == y[j] else between).append(corr_all[i, j])
        print(f"  {name}: correlación media entre instancias -> misma clase "
              f"{np.mean(within):.3f}, clases distintas {np.mean(between):.3f}")

    for name in ("iris", "wine"):
        df = datasets[name]
        X = df.drop(columns="target")
        clases = sorted(df["target"].unique())
        fig, axes = plt.subplots(1, len(clases), figsize=(5.8 * len(clases), 5.5))
        axes = np.atleast_1d(axes)
        for ax, c in zip(axes, clases):
            sub = X[df["target"] == c].iloc[:40]
            corr_c = pd.DataFrame(np.corrcoef(sub.to_numpy()), index=sub.index, columns=sub.index)
            sns.heatmap(corr_c, cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax,
                        cbar=(c == clases[-1]))
            ax.set_title(f"{name} — instancias de la clase {c}")
        fig.tight_layout()
        save_show(fig, f"corr_instancias_por_clase_{name}.png")

    header("EJERCICIO 7 (*): Coordenadas paralelas y reorderización de ejes")
    for name in ("iris", "wine"):
        df = datasets[name]
        X = df.drop(columns="target")
        X01 = pd.DataFrame(MinMaxScaler().fit_transform(X), columns=X.columns)
        plot_df = X01.copy()
        plot_df["clase"] = df["target"].astype(str)

        orig_order = list(X.columns)

        corr = X.corr().abs()
        remaining = orig_order.copy()
        order = [max(remaining, key=lambda c: corr[c].sum())]
        remaining.remove(order[0])
        while remaining:
            nxt = max(remaining, key=lambda c: corr.loc[c, order[-1]])
            order.append(nxt)
            remaining.remove(nxt)

        def mean_adjacent_corr(cols):
            return np.mean([corr.loc[cols[i], cols[i + 1]] for i in range(len(cols) - 1)])

        for suffix, cols in [("original", orig_order), ("reordenado", order)]:
            fig, ax = plt.subplots(figsize=(13, 5.5))
            parallel_coordinates(plot_df[cols + ["clase"]], "clase",
                                 colormap=matplotlib.colormaps[PALETTE].resampled(df["target"].nunique()),
                                 ax=ax, alpha=0.65, linewidth=1.2)
            ax.set_title(f"Coordenadas paralelas — {name} ({suffix})")
            ax.set_ylabel("valor normalizado [0, 1]")
            ax.legend(title="clase", loc="upper right")
            fig.tight_layout()
            save_show(fig, f"paralelas_{name}_{suffix}.png")
        print(f"  {name}: correlación media entre ejes adyacentes -> original "
              f"{mean_adjacent_corr(orig_order):.3f}, reordenado {mean_adjacent_corr(order):.3f}")
        print(f"    orden original:    {', '.join(orig_order)}")
        print(f"    orden reordenado:  {', '.join(order)}")

    print(f"\nFiguras guardadas en: {FIG_DIR}")
    if os.environ.get("DISPLAY"):
        plt.show()

if __name__ == "__main__":
    main()
