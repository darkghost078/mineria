"""Práctica 3: Reglas de asociación (ejercicios 1-5).

Usa apyori.apriori sobre transacciones categóricas.
Datasets en ./datasets/: store_data.csv, titanic.csv, bank_datasets.csv (formato ARFF,
equivalente al bank-data-final.arff del enunciado) y car.data (UCI, categórico).

Ejecución:
    python practica_3.py
"""

from pathlib import Path

import pandas as pd
from apyori import apriori

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"


def load_store_transactions(path=None):
    """store_data.csv: cada fila es una cesta con distinto número de productos."""
    path = path or DATA_DIR / "store_data.csv"
    transactions = []
    for _, row in pd.read_csv(path, header=None).iterrows():
        items = [str(v).strip() for v in row.dropna() if str(v).strip()]
        if items:
            transactions.append(items)
    return transactions


def load_arff_categorical(path):
    """Lee un ARFF con atributos categóricos y devuelve transacciones atributo=valor."""
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    attributes = []
    data_rows = []
    in_data = False
    for line in lines:
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        low = line.lower()
        if low.startswith("@attribute"):
            name = line.split()[1]
            attributes.append(name)
        elif low == "@data":
            in_data = True
        elif in_data:
            parts = [p.strip().strip("'\"") for p in line.split(",")]
            if len(parts) == len(attributes):
                data_rows.append(parts)
    transactions = [[f"{a}={v}" for a, v in zip(attributes, row) if v not in ("?", "")]
                  for row in data_rows]
    return transactions, attributes


def discretize_age(age):
    if pd.isna(age):
        return "unknown"
    age = float(age)
    if age < 12:
        return "child"
    if age < 18:
        return "teen"
    if age < 35:
        return "young"
    if age < 60:
        return "adult"
    return "senior"


def discretize_fare(fare):
    if pd.isna(fare):
        return "unknown"
    fare = float(fare)
    if fare < 8:
        return "low"
    if fare < 15:
        return "mid"
    if fare < 32:
        return "high"
    return "very_high"


def load_titanic_transactions(path=None):
    """Titanic: se discretizan las variables numéricas para obtener ítems categóricos."""
    path = path or DATA_DIR / "titanic.csv"
    df = pd.read_csv(path)
    df["Age_bin"] = df["Age"].apply(discretize_age)
    df["Fare_bin"] = df["Fare"].apply(discretize_fare)
    df["SibSp_bin"] = df["SibSp"].apply(lambda x: "0" if x == 0 else ("1" if x == 1 else "2+"))
    df["Parch_bin"] = df["Parch"].apply(lambda x: "0" if x == 0 else ("1" if x == 1 else "2+"))
    df["Embarked"] = df["Embarked"].fillna("unknown")
    transactions = []
    for _, r in df.iterrows():
        transactions.append([
            f"Survived={'yes' if int(r['Survived']) == 1 else 'no'}",
            f"Pclass={int(r['Pclass'])}",
            f"Sex={r['Sex']}",
            f"Age={r['Age_bin']}",
            f"SibSp={r['SibSp_bin']}",
            f"Parch={r['Parch_bin']}",
            f"Fare={r['Fare_bin']}",
            f"Embarked={r['Embarked']}",
        ])
    return transactions


def load_car_transactions(path=None):
    """Car Evaluation (UCI): 6 atributos categóricos + clase, sin valores numéricos."""
    path = path or DATA_DIR / "car.data"
    names = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
    df = pd.read_csv(path, names=names)
    return [[f"{c}={row[c]}" for c in names] for _, row in df.iterrows()], names


def run_apriori(transactions, min_support, min_confidence, min_lift=1.0,
                max_len=None, order_by="lift"):
    kwargs = dict(min_support=min_support, min_confidence=min_confidence, min_lift=min_lift)
    if max_len is not None:
        kwargs["max_length"] = max_len
    rules = []
    for item in apriori(transactions, **kwargs):
        for st in item.ordered_statistics:
            if not st.items_base:
                continue
            rules.append({
                "antecedente": ", ".join(sorted(st.items_base)),
                "consecuente": ", ".join(sorted(st.items_add)),
                "support": item.support,
                "confidence": st.confidence,
                "lift": st.lift,
                "n_items": len(st.items_base) + len(st.items_add),
            })
    df = pd.DataFrame(rules)
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["antecedente", "consecuente"]).copy()
    ascending = False
    df = df.sort_values(order_by, ascending=ascending).reset_index(drop=True)
    return df


def show_rules(df, n=10, title=None):
    if title:
        print(f"\n--- {title} ---")
    if df.empty:
        print("(no se han generado reglas con estos umbrales)")
        return
    view = df.head(n)[["antecedente", "consecuente", "support", "confidence", "lift"]].copy()
    for col in ("support", "confidence", "lift"):
        view[col] = view[col].map(lambda x: f"{x:.4f}")
    print(view.to_string(index=False))


def header(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def main():
    header("EJERCICIO 1: Reglas sobre el conjunto de la tienda")
    store = load_store_transactions()
    n_items = sum(len(t) for t in store)
    print(f"Transacciones: {len(store)}  |  ítems totales: {n_items}  |  media ítems/cesta: {n_items/len(store):.2f}")
    df_store = run_apriori(store, min_support=0.005, min_confidence=0.25, min_lift=3, order_by="lift")
    print(f"Reglas generadas (con antecedente no vacío): {len(df_store)}")
    show_rules(df_store, n=20, title="Reglas ordenadas por lift")

    header("EJERCICIO 2: Titanic y Bank, ordenados por lift")

    titanic = load_titanic_transactions()
    print(f"\n[TITANIC] Transacciones: {len(titanic)}")
    df_tit = run_apriori(titanic, min_support=0.05, min_confidence=0.5, min_lift=1.0, order_by="lift")
    print(f"Reglas generadas (min_support=0.05, min_confidence=0.5): {len(df_tit)}")
    show_rules(df_tit, n=15, title="Titanic - top 15 por lift")
    show_rules(df_tit.sort_values("confidence", ascending=False).reset_index(drop=True), n=5,
               title="Titanic - top 5 por confianza")

    bank_path = DATA_DIR / "bank_datasets.csv"
    bank, bank_attrs = load_arff_categorical(bank_path)
    print(f"\n[BANK] Transacciones: {len(bank)}  |  atributos: {len(bank_attrs)}")
    print(f"Atributos: {', '.join(bank_attrs)}")
    df_bank = run_apriori(bank, min_support=0.1, min_confidence=0.5, min_lift=1.0, order_by="lift")
    print(f"Reglas generadas (min_support=0.1, min_confidence=0.5): {len(df_bank)}")
    show_rules(df_bank, n=15, title="Bank - top 15 por lift")

    header("EJERCICIO 3: Nuevo conjunto de datos categórico - Car Evaluation (UCI)")
    car, car_attrs = load_car_transactions()
    print(f"Transacciones: {len(car)}  |  atributos: {car_attrs}")
    df_car = run_apriori(car, min_support=0.05, min_confidence=0.6, min_lift=1.0, order_by="lift")
    print(f"Reglas generadas (min_support=0.05, min_confidence=0.6): {len(df_car)}")
    show_rules(df_car, n=15, title="Car - top 15 por lift")

    header("EJERCICIO 4: Las 5 mejores reglas por CONFIANZA y por LIFT (comparación)")
    for name, df in [("titanic", df_tit), ("bank", df_bank), ("car", df_car)]:
        print(f"\n=== {name.upper()} ===")
        by_conf = df.sort_values(["confidence", "lift"], ascending=False).reset_index(drop=True)
        by_lift = df.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
        show_rules(by_conf, n=5, title="Top 5 por CONFIANZA")
        show_rules(by_lift, n=5, title="Top 5 por LIFT")
        topc = set(zip(by_conf.head(5)["antecedente"], by_conf.head(5)["consecuente"]))
        topl = set(zip(by_lift.head(5)["antecedente"], by_lift.head(5)["consecuente"]))
        inter = topc & topl
        print(f"  Reglas comunes en ambos top-5: {len(inter)} de 5")

    header("EJERCICIO 5 (*): Evolución de las reglas al variar soporte y confianza (bank)")
    from mlxtend.frequent_patterns import apriori as ml_apriori, association_rules as ml_rules
    from mlxtend.preprocessing import TransactionEncoder

    te = TransactionEncoder()
    bank_df = pd.DataFrame(te.fit(bank).transform(bank), columns=te.columns_)
    supports = [0.01, 0.02, 0.05, 0.1, 0.2]
    confidences = [0.2, 0.4, 0.6, 0.8]
    grid = []
    for ms in supports:
        freq = ml_apriori(bank_df, min_support=ms, use_colnames=True)
        rules_all = ml_rules(freq, metric="confidence", min_threshold=0.0) if len(freq) else pd.DataFrame()
        if not rules_all.empty:
            rules_all = rules_all[rules_all["lift"] >= 1.0]
        for mc in confidences:
            d = rules_all[rules_all["confidence"] >= mc] if not rules_all.empty else pd.DataFrame()
            grid.append({"min_support": ms, "min_confidence": mc,
                         "n_reglas": len(d),
                         "lift_max": round(float(d["lift"].max()), 3) if not d.empty else 0.0,
                         "conf_max": round(float(d["confidence"].max()), 3) if not d.empty else 0.0,
                         "support_max": round(float(d["support"].max()), 3) if not d.empty else 0.0})
    gdf = pd.DataFrame(grid)
    print("Número de reglas generadas (lift >= 1, antecedente y consecuente no vacíos):")
    pivot = gdf.pivot(index="min_support", columns="min_confidence", values="n_reglas")
    print(pivot.to_string())
    print("\nLift máximo observado:")
    print(gdf.pivot(index="min_support", columns="min_confidence", values="lift_max").to_string())


if __name__ == "__main__":
    main()
