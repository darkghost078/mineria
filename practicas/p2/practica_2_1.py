import warnings
from pathlib import Path

import matplotlib
if not __import__("os").environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_curve, auc
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import p2_common as C

warnings.filterwarnings("ignore", category=FutureWarning)
FIG_DIR = C.FIG_DIR


def header(title):
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


def fixed_models():
    """Tres clasificadores con hiperparámetros fijados a priori de forma razonable."""
    return {
        "Árbol (DT)": lambda: DecisionTreeClassifier(random_state=C.RANDOM_STATE),
        "k-NN (k=5)": lambda: KNeighborsClassifier(n_neighbors=5),
        "SVM (RBF, C=1)": lambda: SVC(kernel="rbf", C=1.0, gamma="scale", random_state=C.RANDOM_STATE),
    }


def main():
    datasets = C.load_datasets()
    methods = fixed_models()
    names = list(methods)
    ds_names = list(datasets)

    header("EJERCICIO 1: Conjuntos de datos obtenidos (16 datasets de UCI + titanic e iris)")
    summary = []
    for name, df in datasets.items():
        X, y = C.split_xy(df)
        summary.append({
            "dataset": name, "instancias": len(y), "atributos": X.shape[1],
            "clases": len(np.unique(y)), "min_por_clase": int(pd.Series(y).value_counts().min()),
            "valores_perdidos": int(X.isna().sum().sum()),
        })
    print(pd.DataFrame(summary).to_string(index=False))

    header("EJERCICIOS 3.1 y 3.2: Validación cruzada (10 particiones), accuracy y F1-macro")
    rows = []
    acc = {m: [] for m in names}
    f1 = {m: [] for m in names}
    for dname in ds_names:
        X, y = C.split_xy(datasets[dname])
        for m in names:
            r = C.evaluate_cv(X, y, methods[m], n_splits=10, scoring=("accuracy", "f1_macro"))
            acc[m].append(r["accuracy"])
            f1[m].append(r["f1_macro"])
            rows.append({"dataset": dname, "particiones": r["n_splits"], "modelo": m,
                         "accuracy": r["accuracy"], "acc_std": r["accuracy_std"],
                         "f1_macro": r["f1_macro"], "f1_std": r["f1_macro_std"]})
    results = pd.DataFrame(rows)
    print(results.pivot(index="dataset", columns="modelo", values="accuracy").round(4).to_string())
    print("\nF1-macro:")
    print(results.pivot(index="dataset", columns="modelo", values="f1_macro").round(4).to_string())
    print("\nResumen medio:")
    print(results.groupby("modelo")[["accuracy", "f1_macro"]].mean().round(4).to_string())
    acc_matrix = np.column_stack([acc[m] for m in names])

    header("EJERCICIO 4: Test de Wilcoxon, rangos de Friedman y test de Iman-Davenport")
    fr = C.friedman_test(acc_matrix)
    print("Rangos medios de Friedman (1 = mejor):")
    for m, r in zip(names, fr["mean_ranks"]):
        print(f"  {m:18s} {r:.3f}   (suma de rangos = {fr['rank_sums'][names.index(m)]:.1f})")
    print(f"\nFriedman: chi2 = {fr['chi2']:.4f}, p = {fr['p_value']:.6f}")
    print(f"Iman-Davenport: F = {fr['F_id']:.4f} (gl {fr['k']-1}, {(fr['k']-1)*(fr['N']-1)}), "
          f"p = {fr['p_id']:.6f}")
    C.plot_mean_ranks(fr["mean_ranks"], names,
                      "Rangos medios de Friedman y diagrama CD (2.1)",
                      "friedman_ranks_2_1.png",
                      cd=C.nemenyi_critical_difference(fr["k"], fr["N"])[1])
    print("Figura guardada: figuras/friedman_ranks_2_1.png")

    print("\nTest de Wilcoxon entre dos algoritmos:")
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        w = C.wilcoxon_test(acc[names[i]], acc[names[j]])
        print(f"  {names[i]} vs {names[j]}: gana {names[i]} en {w['wins_a']}, {names[j]} en "
              f"{w['wins_b']}, empates {w['ties']}; R+ = {w['R_plus']:.1f}, R- = {w['R_minus']:.1f}, "
              f"p = {w['p_value']:.5f}"
              + ("  (* significativo a 0.05)" if w["p_value"] < 0.05 else ""))

    header("EJERCICIO 5: Procedimiento de Holm (comparar el mejor según Friedman con el resto)")
    best = int(np.argmin(fr["mean_ranks"]))
    others = [i for i in range(len(names)) if i != best]
    p_raw = [C.wilcoxon_test(acc[names[best]], acc[names[i]])["p_value"] for i in others]
    p_holm = C.holm_adjust(p_raw)
    print(f"Mejor clasificador por rango medio: {names[best]} ({fr['mean_ranks'][best]:.3f})")
    df_holm = pd.DataFrame({"comparación": [f"{names[best]} vs {names[i]}" for i in others],
                            "p_wilcoxon": p_raw, "p_holm": p_holm,
                            "significativo_0.05": np.array(p_holm) < 0.05})
    print(df_holm.round(5).to_string(index=False))

    header("EJERCICIO 6: Procedimiento de Bonferroni-Dunn (todas las parejas)")
    k, N = fr["k"], fr["N"]
    q_alpha, cd = C.nemenyi_critical_difference(k, N, alpha=0.05)
    print(f"N = {N} datasets, k = {k} clasificadores, q_0.05 = {q_alpha:.4f}, CD = {cd:.4f}")
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = abs(fr["mean_ranks"][i] - fr["mean_ranks"][j])
            pairs.append({"pareja": f"{names[i]} - {names[j]}", "diferencia_rangos": diff,
                          "significativa": diff > cd})
    print(pd.DataFrame(pairs).round(4).to_string(index=False))
    C.plot_mean_ranks(fr["mean_ranks"], names,
                      "Bonferroni-Dunn: diferencias críticas (2.1)",
                      "bonferroni_dunn_2_1.png", cd=cd)
    print("Figura guardada: figuras/bonferroni_dunn_2_1.png")

    header("EJERCICIO 7: Validación de hiperparámetros con GridSearchCV (SVM)")
    grid = {"model__C": [0.1, 1.0, 10.0],
            "model__gamma": ["scale", 0.01, 0.1],
            "model__kernel": ["rbf", "linear"]}
    rows = []
    acc_tuned = []
    for dname in ds_names:
        X, y = C.split_xy(datasets[dname])
        pipe = C.build_pipeline(X, SVC(random_state=C.RANDOM_STATE))
        k_in = C.n_splits_for(y, 5)
        cv_in = StratifiedKFold(n_splits=k_in, shuffle=True, random_state=C.RANDOM_STATE)
        gs = GridSearchCV(pipe, grid, cv=cv_in, scoring="accuracy", n_jobs=-1, refit=True)
        gs.fit(X, y)
        acc_tuned.append(gs.best_score_)
        r_fixed = C.evaluate_cv(X, y, methods["SVM (RBF, C=1)"], n_splits=10,
                                scoring=("accuracy",))
        rows.append({"dataset": dname, "SVM_fijo": r_fixed["accuracy"],
                     "SVM_grid": gs.best_score_, "mejora": gs.best_score_ - r_fixed["accuracy"],
                     "mejor_config": str(gs.best_params_).replace("model__", "")})
    df_grid = pd.DataFrame(rows)
    print(df_grid.round(4).to_string(index=False))
    print(f"\nAccuracy media: SVM fijo = {df_grid['SVM_fijo'].mean():.4f}, "
          f"SVM con grid search = {df_grid['SVM_grid'].mean():.4f}")
    w = C.wilcoxon_test(acc_tuned, acc["SVM (RBF, C=1)"])
    print(f"Wilcoxon (grid vs fijo): gana grid en {w['wins_a']}, fijo en {w['wins_b']}, "
          f"empates {w['ties']}, p = {w['p_value']:.5f}")

    header("EJERCICIO 8 (*): Hold out 66%/33% vs validación cruzada (DT y k-NN)")
    rows = []
    for dname in ds_names:
        X, y = C.split_xy(datasets[dname])
        for m in ["Árbol (DT)", "k-NN (k=5)"]:
            cv_acc = np.mean(acc[m][ds_names.index(dname)])
            ho = []
            for rep in range(20):
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, train_size=0.66,
                    stratify=y, random_state=C.RANDOM_STATE + rep)
                pipe = C.build_pipeline(X_tr, methods[m]()).fit(X_tr, y_tr)
                ho.append(accuracy_score(y_te, pipe.predict(X_te)))
            rows.append({"dataset": dname, "modelo": m, "CV_10fold": cv_acc,
                         "holdout_media": np.mean(ho), "holdout_std": np.std(ho),
                         "diferencia": np.mean(ho) - cv_acc})
    df_ho = pd.DataFrame(rows)
    print(df_ho.round(4).to_string(index=False))
    print("\nResumen por modelo:")
    print(df_ho.groupby("modelo")[["CV_10fold", "holdout_media", "holdout_std", "diferencia"]].mean().round(4).to_string())

    header("EJERCICIO 9 (*): Curva ROC y AUC (dataset pima, 2 clases)")
    X, y = C.split_xy(datasets["pima"])
    y_bin = (y == "1").astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_bin, test_size=0.33,
                                             stratify=y_bin, random_state=C.RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(7, 6))
    for m, color in [("Árbol (DT)", "#1f77b4"), ("k-NN (k=5)", "#ff7f0e")]:
        pipe = C.build_pipeline(X_tr, methods[m]()).fit(X_tr, y_tr)
        prob = pipe.predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{m} (AUC = {roc_auc:.3f})")
        print(f"  {m}: AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="clasificador aleatorio")
    ax.set_xlabel("Tasa de falsos positivos (FPR)")
    ax.set_ylabel("Tasa de verdaderos positivos (TPR)")
    ax.set_title("Curva ROC — pima-indians-diabetes")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.savefig(FIG_DIR / "roc_2_1.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("Figura guardada: figuras/roc_2_1.png")

    header("EJERCICIO 10 (*): Test de Nemenyi (10 datasets, 3 modelos)")
    ten = ds_names[:10]
    acc10 = np.column_stack([np.array(acc[m])[:10] for m in names])
    fr10 = C.friedman_test(acc10)
    k10, N10 = fr10["k"], fr10["N"]
    q10, cd10 = C.nemenyi_critical_difference(k10, N10, 0.05)
    print(f"Datasets: {', '.join(ten)}")
    print("Rangos medios:", {m: round(r, 3) for m, r in zip(names, fr10["mean_ranks"])})
    print(f"Iman-Davenport: F = {fr10['F_id']:.4f}, p = {fr10['p_id']:.6f}")
    print(f"Nemenyi: q_0.05 = {q10:.4f}, CD = {cd10:.4f}")
    p_nem = C.nemenyi_pvalues(fr10["mean_ranks"], k10, N10)
    p_nem.index = names
    p_nem.columns = names
    print("\np-values ajustados de Nemenyi:")
    print(p_nem.round(4).to_string())
    C.plot_mean_ranks(fr10["mean_ranks"], names,
                      "Test de Nemenyi (10 datasets, 3 modelos)",
                      "nemenyi_2_1.png", cd=cd10)
    print("Figura guardada: figuras/nemenyi_2_1.png")


if __name__ == "__main__":
    main()
