import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              GradientBoostingClassifier)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import p2_common as C

warnings.filterwarnings("ignore", category=FutureWarning)


def header(title):
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


def base_tree():
    return DecisionTreeClassifier(random_state=C.RANDOM_STATE)


def base_svm():
    return SVC(kernel="rbf", C=1.0, gamma="scale", random_state=C.RANDOM_STATE)


def methods():
    """Seis configuraciones: 2 bases, 2 Bagging y 2 Boosting."""
    return {
        "Base DT": base_tree,
        "Base SVM": base_svm,
        "Bagging(DT)": lambda: BaggingClassifier(
            estimator=base_tree(), n_estimators=10, random_state=C.RANDOM_STATE),
        "Bagging(SVM)": lambda: BaggingClassifier(
            estimator=base_svm(), n_estimators=10, max_samples=0.8,
            random_state=C.RANDOM_STATE),
        "AdaBoost(DT)": lambda: AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=C.RANDOM_STATE),
            n_estimators=50, learning_rate=1.0, random_state=C.RANDOM_STATE),
        "GradientBoosting": lambda: GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3,
            random_state=C.RANDOM_STATE),
    }


def main():
    datasets = C.load_datasets()
    ds_names = list(datasets)
    clfs = methods()
    names = list(clfs)

    header("EJERCICIOS 1, 2.1, 2.2 y 2.3: Métodos base, Bagging y Boosting (CV 10 particiones)")
    rows = []
    acc = {m: [] for m in names}
    for dname in ds_names:
        X, y = C.split_xy(datasets[dname])
        for m in names:
            r = C.evaluate_cv(X, y, clfs[m], n_splits=10, scoring=("accuracy", "f1_macro"))
            acc[m].append(r["accuracy"])
            rows.append({"dataset": dname, "particiones": r["n_splits"], "método": m,
                         "accuracy": r["accuracy"], "acc_std": r["accuracy_std"],
                         "f1_macro": r["f1_macro"]})
    results = pd.DataFrame(rows)
    print("Accuracy (media de CV):")
    print(results.pivot(index="dataset", columns="método", values="accuracy").round(4).to_string())
    print("\nF1-macro (media de CV):")
    print(results.pivot(index="dataset", columns="método", values="f1_macro").round(4).to_string())
    print("\nAccuracy media global:")
    print(results.groupby("método")["accuracy"].mean().round(4).sort_values(ascending=False).to_string())
    acc_matrix = np.column_stack([acc[m] for m in names])

    header("EJERCICIO 2.4: Iman-Davenport y Wilcoxon (agrupaciones frente a base)")
    fr = C.friedman_test(acc_matrix)
    print("Rangos medios de Friedman (1 = mejor):")
    for m, r in zip(names, fr["mean_ranks"]):
        print(f"  {m:20s} {r:.3f}")
    print(f"\nFriedman: chi2 = {fr['chi2']:.4f}, p = {fr['p_value']:.6f}")
    print(f"Iman-Davenport: F = {fr['F_id']:.4f} (gl {fr['k']-1}, {(fr['k']-1)*(fr['N']-1)}), "
          f"p = {fr['p_id']:.6f}")
    k, N = fr["k"], fr["N"]
    _, cd = C.nemenyi_critical_difference(k, N)
    C.plot_mean_ranks(fr["mean_ranks"], names,
                      "Rangos medios de Friedman y CD (2.3)",
                      "friedman_ranks_2_3.png", cd=cd)
    print("Figura guardada: figuras/friedman_ranks_2_3.png")

    significant = fr["p_id"] < 0.05
    print(f"\n¿Diferencias significativas globales (alpha=0.05)? {significant}")
    if significant:
        comparisons = [
            ("Bagging(DT)", "Base DT"), ("Bagging(SVM)", "Base SVM"),
            ("AdaBoost(DT)", "Base DT"), ("AdaBoost(DT)", "Base SVM"),
            ("GradientBoosting", "Base DT"), ("GradientBoosting", "Base SVM"),
            ("Bagging(DT)", "Base SVM"), ("Bagging(SVM)", "Base DT"),
        ]
        raw = []
        for ens, base in comparisons:
            w = C.wilcoxon_test(acc[ens], acc[base])
            raw.append(w["p_value"])
            print(f"  {ens:18s} vs {base:10s}: gana ensemble {w['wins_a']:2d}, base {w['wins_b']:2d}, "
                  f"empates {w['ties']:2d}, p = {w['p_value']:.5f}"
                  + ("  (*)" if w["p_value"] < 0.05 else ""))
        adj = C.holm_adjust(raw)
        print("\nAjuste de Holm sobre las comparaciones anteriores:")
        for (ens, base), p, pa in zip(comparisons, raw, adj):
            print(f"  {ens:18s} vs {base:10s}: p = {p:.5f}, p_holm = {pa:.5f}"
                  + ("  (* significativo)" if pa < 0.05 else ""))
        print(f"\nCD de Nemenyi (k={k}, N={N}) = {cd:.4f}")

    header("EJERCICIO 4 (*): Influencia de GridSearchCV en ensembles frente a bases")
    subset = ["iris", "wine", "titanic", "pima", "glass"]
    grids = {
        "Base DT": {"model__max_depth": [3, 5, 10, None],
                    "model__min_samples_leaf": [1, 5]},
        "Base SVM": {"model__C": [0.1, 1.0, 10.0],
                     "model__gamma": ["scale", 0.01, 0.1]},
        "Bagging(DT)": {"model__n_estimators": [10, 30],
                        "model__max_samples": [0.5, 1.0],
                        "model__estimator__max_depth": [3, None]},
        "AdaBoost(DT)": {"model__n_estimators": [30, 100],
                         "model__learning_rate": [0.1, 1.0]},
    }
    rows = []
    for dname in subset:
        X, y = C.split_xy(datasets[dname])
        cv_in = StratifiedKFold(n_splits=C.n_splits_for(y, 5), shuffle=True,
                                random_state=C.RANDOM_STATE)
        for m, grid in grids.items():
            pipe = C.build_pipeline(X, clfs[m]())
            gs = GridSearchCV(pipe, grid, cv=cv_in, scoring="accuracy", n_jobs=-1)
            gs.fit(X, y)
            fixed = acc[m][ds_names.index(dname)]
            rows.append({"dataset": dname, "método": m, "fijo": fixed,
                         "con_grid": gs.best_score_, "mejora": gs.best_score_ - fixed,
                         "mejor_config": str(gs.best_params_)
                         .replace("model__", "").replace("estimator__", "base_")})
    df4 = pd.DataFrame(rows)
    print(df4.round(4).to_string(index=False))
    print("\nMejora media por método:")
    print(df4.groupby("método")["mejora"].mean().round(4).to_string())


if __name__ == "__main__":
    main()
