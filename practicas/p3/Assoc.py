import pandas as pd

from apyori import apriori

dataset = pd.read_csv("store_data.csv", header=None, index_col=None)

transactions = []
for i, row in dataset.iterrows():
    row = row.dropna().astype(str)
    transactions.append(row.tolist())

rules = apriori(transactions, min_support=0.005, min_confidence=0.25, min_lift=3)


results = []
for item in rules:
    for rule in item.ordered_statistics:
        results.append(
            {
                "items_base": set(rule.items_base),
                "items_add": set(rule.items_add),
                "support": item.support,
                "confidence": rule.confidence,
                "lift": rule.lift,
            }
        )

df_results = pd.DataFrame(results)

for i, rule in df_results.iterrows():
    print(f"Rule: {set(rule['items_base'])} -> {set(rule['items_add'])}")
    print(f"Support: {rule['support']}")
    print(f"Confidence: {rule['confidence']}")
    print(f"Lift: {rule['lift']}")
    print("=====================================")

df_results.to_csv("results.csv")
