import warnings

import numpy as np
import pandas as pd
import wittgenstein as lw
from scipy.stats import binomtest, chi2 as chi2_dist
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import p2_common as C

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="wittgenstein")


def header(title):
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


def ripper_predictions(model, X, neg_class):
    """wittgenstein.predict devuelve booleanos (pertenencia a pos_class)."""
    preds = np.asarray(model.predict(X), dtype=bool)
    return np.where(preds, model.pos_class, neg_class)


def main():
    datasets = C.load_datasets()

    header("EJERCICIO 1: Conjuntos binarios seleccionados para RIPPER")
    ripper_sets = {
        "titanic": "1",
        "breast-cancer": "recurrence-events",
        "vote": "democrat",
        "hepatitis": "die",
    }
    rows = []
    for name, pos in ripper_sets.items():
        df = datasets[name]
        X, y = C.split_xy(df)
        n_cat = sum(not pd.api.types.is_numeric_dtype(t) for t in X.dtypes)
        rows.append({"dataset": name, "instancias": len(y), "atributos": X.shape[1],
                     "nominales": n_cat, "clase_positiva": pos,
                     "positivos": int((y == pos).sum())})
    print(pd.DataFrame(rows).to_string(index=False))

    header("EJERCICIO 2: RIPPER (wittgenstein) frente al árbol de decisión")
    acc_rip, acc_dt = [], []
    for name, pos in ripper_sets.items():
        df = datasets[name].copy()
        X, y = C.split_xy(df)
        neg_class = [c for c in np.unique(y) if c != pos][0]
        k = C.n_splits_for(y, 10)
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=C.RANDOM_STATE)

        full = lw.RIPPER(k=2, dl_allowance=64, prune_size=0.33,
                         random_state=C.RANDOM_STATE, verbosity=0)
        full.fit(df, class_feat="target", pos_class=pos)
        print(f"\n--- {name} (clase positiva: {pos}) ---")
        print("Reglas RIPPER:")
        full.out_model()

        rip_metrics = {m: [] for m in ("accuracy", "f1", "precision", "recall")}
        dt_metrics = {m: [] for m in ("accuracy", "f1", "precision", "recall")}
        for tr, te in cv.split(X, y):
            tr_df, te_X, te_y = df.iloc[tr], X.iloc[te], y[te]
            rip = lw.RIPPER(random_state=C.RANDOM_STATE, verbosity=0)
            rip.fit(tr_df, class_feat="target", pos_class=pos)
            pred_rip = ripper_predictions(rip, te_X, neg_class)
            tree = C.build_pipeline(X, DecisionTreeClassifier(random_state=C.RANDOM_STATE))
            tree.fit(X.iloc[tr], y[tr])
            pred_dt = tree.predict(te_X)
            for store, pred in [(rip_metrics, pred_rip), (dt_metrics, pred_dt)]:
                store["accuracy"].append(accuracy_score(te_y, pred))
                store["f1"].append(f1_score(te_y, pred, pos_label=pos, zero_division=0))
                store["precision"].append(precision_score(te_y, pred, pos_label=pos, zero_division=0))
                store["recall"].append(recall_score(te_y, pred, pos_label=pos, zero_division=0))
        acc_rip.append(np.mean(rip_metrics["accuracy"]))
        acc_dt.append(np.mean(dt_metrics["accuracy"]))
        print("  Métricas medias (CV estratificada):")
        print(f"  {'RIPPER':10s} acc={np.mean(rip_metrics['accuracy']):.4f}  "
              f"F1={np.mean(rip_metrics['f1']):.4f}  prec={np.mean(rip_metrics['precision']):.4f}  "
              f"rec={np.mean(rip_metrics['recall']):.4f}")
        print(f"  {'Árbol':10s} acc={np.mean(dt_metrics['accuracy']):.4f}  "
              f"F1={np.mean(dt_metrics['f1']):.4f}  prec={np.mean(dt_metrics['precision']):.4f}  "
              f"rec={np.mean(dt_metrics['recall']):.4f}")
        print("  Matriz de confusión RIPPER (filas=reales, columnas=predichas, orden "
              f"[{neg_class}, {pos}]):")
        pred_all = ripper_predictions(full, X, neg_class)
        print("   ", confusion_matrix(y, pred_all, labels=[neg_class, pos]).tolist())

    w = C.wilcoxon_test(acc_rip, acc_dt)
    print(f"\nComparación RIPPER vs Árbol (Wilcoxon, N={len(ripper_sets)}): "
          f"gana RIPPER en {w['wins_a']}, árbol en {w['wins_b']}, p = {w['p_value']:.5f}")

    header("EJERCICIO 3: SVM lineal (C=1) frente al árbol de decisión (16 datasets)")
    ds_names = list(datasets)
    rows = []
    acc_lin, acc_dt16 = [], []
    for name in ds_names:
        X, y = C.split_xy(datasets[name])
        r_svm = C.evaluate_cv(X, y, lambda: SVC(kernel="linear", C=1.0, random_state=C.RANDOM_STATE),
                              scoring=("accuracy", "f1_macro"))
        r_dt = C.evaluate_cv(X, y, lambda: DecisionTreeClassifier(random_state=C.RANDOM_STATE),
                             scoring=("accuracy", "f1_macro"))
        acc_lin.append(r_svm["accuracy"])
        acc_dt16.append(r_dt["accuracy"])
        rows.append({"dataset": name, "SVM_lineal_acc": r_svm["accuracy"],
                     "Árbol_acc": r_dt["accuracy"], "diferencia": r_svm["accuracy"] - r_dt["accuracy"],
                     "SVM_f1": r_svm["f1_macro"], "Árbol_f1": r_dt["f1_macro"]})
    df3 = pd.DataFrame(rows)
    print(df3.round(4).to_string(index=False))
    print(f"\nMedias: SVM lineal = {df3['SVM_lineal_acc'].mean():.4f}, "
          f"Árbol = {df3['Árbol_acc'].mean():.4f}")
    w = C.wilcoxon_test(acc_lin, acc_dt16)
    print(f"Wilcoxon: gana SVM en {w['wins_a']}, árbol en {w['wins_b']}, "
          f"empates {w['ties']}, p = {w['p_value']:.5f}")

    header("EJERCICIO 4: GridSearchCV sobre SVM (rejilla del enunciado)")
    parameters = [
        {"kernel": ["rbf"], "gamma": [0.01, 0.1, 1.0], "C": [1, 10, 100, 1000]},
        {"kernel": ["linear"], "C": [1, 10, 100, 1000]},
    ]
    parameters_pipe = [{f"model__{k}": v for k, v in p.items()} for p in parameters]
    rows = []
    acc_best = []
    for name in ds_names:
        X, y = C.split_xy(datasets[name])
        pipe = C.build_pipeline(X, SVC(cache_size=500, random_state=C.RANDOM_STATE))
        cv_in = StratifiedKFold(n_splits=C.n_splits_for(y, 5), shuffle=True,
                                random_state=C.RANDOM_STATE)
        gs = GridSearchCV(pipe, parameters_pipe, cv=cv_in, scoring="accuracy", n_jobs=-1)
        gs.fit(X, y)
        acc_best.append(gs.best_score_)
        rows.append({"dataset": name, "SVM_lineal_C1": acc_lin[ds_names.index(name)],
                     "SVM_grid": gs.best_score_,
                     "mejora": gs.best_score_ - acc_lin[ds_names.index(name)],
                     "mejor_config": str(gs.best_params_).replace("model__", "")})
    df4 = pd.DataFrame(rows)
    print(df4.round(4).to_string(index=False))
    print(f"\nMedias: SVM lineal C=1 = {df4['SVM_lineal_C1'].mean():.4f}, "
          f"SVM con grid search = {df4['SVM_grid'].mean():.4f}, "
          f"Árbol = {df3['Árbol_acc'].mean():.4f}")
    w = C.wilcoxon_test(acc_best, acc_lin)
    print(f"Wilcoxon (grid vs lineal fijo): gana grid en {w['wins_a']}, fijo en {w['wins_b']}, "
          f"empates {w['ties']}, p = {w['p_value']:.5f}")

    header("EJERCICIO 5 (*): Alta dimensionalidad (ARCENE, 10000 atributos) y McNemar")
    Xa, ya = C.load_arcene()
    k = C.n_splits_for(ya, 5)
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=C.RANDOM_STATE)
    models = {
        "SVM lineal (C=1)": lambda: SVC(kernel="linear", C=1.0, random_state=C.RANDOM_STATE),
        "SVM RBF (C=10)": lambda: SVC(kernel="rbf", C=10.0, gamma="scale", random_state=C.RANDOM_STATE),
        "Árbol (DT)": lambda: DecisionTreeClassifier(random_state=C.RANDOM_STATE),
    }
    for label, fn in models.items():
        r = C.evaluate_cv(Xa, ya, fn, n_splits=k, scoring=("accuracy", "f1_macro"))
        print(f"  {label:18s} accuracy = {r['accuracy']:.4f}  F1 = {r['f1_macro']:.4f}")

    pred_svm = cross_val_predict(C.build_pipeline(Xa, models["SVM lineal (C=1)"]()),
                                 Xa, ya, cv=cv, n_jobs=-1)
    pred_dt = cross_val_predict(C.build_pipeline(Xa, models["Árbol (DT)"]()),
                                Xa, ya, cv=cv, n_jobs=-1)
    ok_svm = pred_svm == ya
    ok_dt = pred_dt == ya
    b = int(np.sum(ok_svm & ~ok_dt))
    c = int(np.sum(~ok_svm & ok_dt))
    both_ok = int(np.sum(ok_svm & ok_dt))
    both_bad = int(np.sum(~ok_svm & ~ok_dt))
    table = np.array([[both_ok, c], [b, both_bad]])
    p_exact = binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) > 0 else 1.0
    chi2_stat = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) > 0 else 0.0
    p_chi2 = chi2_dist.sf(chi2_stat, 1)
    print("\nTabla de contingencia de aciertos (filas=SVM, columnas=Árbol):")
    print(pd.DataFrame(table, index=["SVM correcto", "SVM incorrecto"],
                       columns=["Árbol correcto", "Árbol incorrecto"]).to_string())
    print(f"Discordantes: b (solo SVM acierta) = {b}, c (solo árbol acierta) = {c}")
    print(f"McNemar exacto (binomial): p = {p_exact:.6f}; "
          f"aproximación chi2 con corrección de Yates: chi2 = {chi2_stat:.4f}, p = {p_chi2:.6f}")


if __name__ == "__main__":
    main()
