import warnings

import itertools
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
from sklearn.svm import LinearSVC

import p2_common as C

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def header(title):
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


def binary_svm():
    return LinearSVC(C=1.0, max_iter=10000, random_state=C.RANDOM_STATE)


class ExhaustiveECOCClassifier(BaseEstimator, ClassifierMixin):
    """ECOC con matriz de codificación exhaustiva (todas las particiones binarias únicas).

    Para K clases se generan 2^(K-1) - 1 columnas (+1/-1) no constantes y sin
    duplicados por complemento; cada columna entrena un LinearSVC binario y la
    predicción se hace por mínima distancia de Hamming al código de cada clase.
    """

    def __init__(self, estimator=None):
        self.estimator = estimator

    def _codebook(self, K):
        cols = []
        for bits in itertools.product([1, -1], repeat=K):
            if all(b == 1 for b in bits) or all(b == -1 for b in bits):
                continue
            canonical = bits if bits[0] == 1 else tuple(-b for b in bits)
            if canonical not in cols:
                cols.append(canonical)
        return np.array(cols, dtype=int).T

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        self.code_ = self._codebook(K)
        y_idx = np.searchsorted(self.classes_, y)
        self.estimators_ = []
        for j in range(self.code_.shape[1]):
            labels = self.code_[y_idx, j]
            clf = binary_svm() if self.estimator is None else clone(self.estimator)
            clf.fit(X, labels)
            self.estimators_.append(clf)
        return self

    def predict(self, X):
        preds = np.column_stack([np.where(clf.predict(X) >= 0, 1, -1)
                                 for clf in self.estimators_])
        dist = np.stack([np.sum(preds != self.code_[c], axis=1)
                         for c in range(len(self.classes_))], axis=1)
        return self.classes_[np.argmin(dist, axis=1)]


def methods():
    return {
        "Base (LinearSVC)": binary_svm,
        "OVO": lambda: OneVsOneClassifier(binary_svm()),
        "OVA": lambda: OneVsRestClassifier(binary_svm()),
        "ECOC (aleatorio)": lambda: OutputCodeClassifier(
            binary_svm(), code_size=1.5, random_state=C.RANDOM_STATE),
        "ECOC (exhaustivo)": lambda: ExhaustiveECOCClassifier(),
    }


def main():
    all_data = C.load_datasets()
    multiclass = [name for name, df in all_data.items() if df["target"].nunique() > 2]
    names4 = ["Base (LinearSVC)", "OVO", "OVA", "ECOC (aleatorio)"]
    clfs = methods()

    header("EJERCICIO 1: Conjuntos de datos con más de 2 clases")
    rows = []
    for name in multiclass:
        X, y = C.split_xy(all_data[name])
        rows.append({"dataset": name, "instancias": len(y), "atributos": X.shape[1],
                     "clases": len(np.unique(y)),
                     "min_por_clase": int(pd.Series(y).value_counts().min()),
                     "particiones_CV": C.n_splits_for(y, 10)})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nTotal: {len(multiclass)} datasets multiclase (de los 16 disponibles).")

    header("EJERCICIOS 2 y 3: Clasificador base, OVO, OVA y ECOC (CV 10 particiones)")
    res = []
    acc = {m: [] for m in names4}
    for dname in multiclass:
        X, y = C.split_xy(all_data[dname])
        for m in names4:
            r = C.evaluate_cv(X, y, clfs[m], n_splits=10, scoring=("accuracy", "f1_macro"))
            acc[m].append(r["accuracy"])
            res.append({"dataset": dname, "método": m, "accuracy": r["accuracy"],
                        "f1_macro": r["f1_macro"]})
    df = pd.DataFrame(res)
    print("Accuracy:")
    print(df.pivot(index="dataset", columns="método", values="accuracy").round(4).to_string())
    print("\nF1-macro:")
    print(df.pivot(index="dataset", columns="método", values="f1_macro").round(4).to_string())
    print("\nAccuracy media:")
    print(df.groupby("método")["accuracy"].mean().round(4).to_string())
    acc_matrix4 = np.column_stack([acc[m] for m in names4])

    header("EJERCICIO 4 (*): ECOC con matriz de codificación exhaustiva (K <= 4)")
    small = [d for d in multiclass if all_data[d]["target"].nunique() <= 4]
    rows = []
    acc_exh = []
    acc_base_small = []
    for dname in small:
        X, y = C.split_xy(all_data[dname])
        K = len(np.unique(y))
        ecoc = ExhaustiveECOCClassifier()
        ecoc.fit(C.make_preprocessor(X).fit_transform(X), y)
        n_bits = ecoc.code_.shape[1]
        r_exh = C.evaluate_cv(X, y, clfs["ECOC (exhaustivo)"], n_splits=10,
                              scoring=("accuracy",))
        r_base = C.evaluate_cv(X, y, clfs["Base (LinearSVC)"], n_splits=10,
                               scoring=("accuracy",))
        acc_exh.append(r_exh["accuracy"])
        acc_base_small.append(r_base["accuracy"])
        rows.append({"dataset": dname, "clases": K, "columnas_código": n_bits,
                     "Base": r_base["accuracy"], "OVO": acc[names4[1]][multiclass.index(dname)],
                     "OVA": acc[names4[2]][multiclass.index(dname)],
                     "ECOC_aleatorio": acc[names4[3]][multiclass.index(dname)],
                     "ECOC_exhaustivo": r_exh["accuracy"]})
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    w = C.wilcoxon_test(acc_exh, acc_base_small)
    print(f"\nWilcoxon (ECOC exhaustivo vs base, N={len(small)}): gana exhaustivo en "
          f"{w['wins_a']}, base en {w['wins_b']}, empates {w['ties']}, p = {w['p_value']:.5f}")
    header("EJERCICIO 5: Iman-Davenport y Wilcoxon (métodos multiclase)")
    fr = C.friedman_test(acc_matrix4)
    print("Rangos medios de Friedman (1 = mejor):")
    for m, r in zip(names4, fr["mean_ranks"]):
        print(f"  {m:20s} {r:.3f}")
    print(f"\nFriedman: chi2 = {fr['chi2']:.4f}, p = {fr['p_value']:.6f}")
    print(f"Iman-Davenport: F = {fr['F_id']:.4f} (gl {fr['k']-1}, {(fr['k']-1)*(fr['N']-1)}), "
          f"p = {fr['p_id']:.6f}")
    pairs = [("OVO", "Base (LinearSVC)"), ("OVA", "Base (LinearSVC)"),
             ("ECOC (aleatorio)", "Base (LinearSVC)"),
             ("OVO", "OVA"), ("OVO", "ECOC (aleatorio)"), ("OVA", "ECOC (aleatorio)")]
    raw, labels = [], []
    for a, b in pairs:
        w = C.wilcoxon_test(acc[a], acc[b])
        raw.append(w["p_value"])
        labels.append(f"{a} vs {b}")
        print(f"  {a:18s} vs {b:18s}: gana {a} en {w['wins_a']:2d}, {b} en {w['wins_b']:2d}, "
              f"empates {w['ties']:2d}, p = {w['p_value']:.5f}")
    adj = C.holm_adjust(raw)
    print("\nHolm sobre las comparaciones por parejas:")
    for lab, p, pa in zip(labels, raw, adj):
        print(f"  {lab:38s}: p = {p:.5f}, p_holm = {pa:.5f}"
              + ("  (* significativo)" if pa < 0.05 else ""))

    header("EJERCICIO 6 (*): Test de Nemenyi")
    k, N = fr["k"], fr["N"]
    q, cd = C.nemenyi_critical_difference(k, N, 0.05)
    print(f"N = {N} datasets, k = {k} métodos, q_0.05 = {q:.4f}, CD = {cd:.4f}")
    p_nem = C.nemenyi_pvalues(fr["mean_ranks"], k, N)
    p_nem.index = names4
    p_nem.columns = names4
    print("\np-values ajustados de Nemenyi:")
    print(p_nem.round(4).to_string())
    C.plot_mean_ranks(fr["mean_ranks"], names4,
                      "Rangos medios y test de Nemenyi (2.4)",
                      "nemenyi_2_4.png", cd=cd)
    print("Figura guardada: figuras/nemenyi_2_4.png")


if __name__ == "__main__":
    main()
