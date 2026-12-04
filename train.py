import json
import os
import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PARAMS = {"model": "LogisticRegression", "C": 0.01, "test_size": 0.25, "random_state": 42}
PARAMS.update(json.loads(os.environ.get("DATATRACE_PARAMS") or "{}"))
DATA = "data/penguins.csv"

NUMERIC = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
CATEGORICAL = ["island", "sex"]

df = pd.read_csv(DATA)
print(f"Loaded {len(df)} penguins x {df.shape[1]} columns")
df = df.dropna(subset=NUMERIC + CATEGORICAL)
print(f"After dropping rows with missing values: {len(df)}")

X, y = df[NUMERIC + CATEGORICAL], df["species"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=PARAMS["test_size"], random_state=PARAMS["random_state"], stratify=y)

model = Pipeline([
    ("prep", ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])),
    ("clf", LogisticRegression(C=PARAMS["C"], max_iter=1000)),
])
model.fit(X_train, y_train)
pred = model.predict(X_test)

metrics = {
    "accuracy": accuracy_score(y_test, pred),
    "f1_macro": f1_score(y_test, pred, average="macro"),
    "train_rows": len(X_train),
    "test_rows": len(X_test),
}
for name, value in metrics.items():
    print(f"{name:>10}: {value:.4f}" if isinstance(value, float) else f"{name:>10}: {value}")

Path("artifacts").mkdir(exist_ok=True)
with open("artifacts/model.pkl", "wb") as handle:
    pickle.dump(model, handle)
Path("artifacts/results.json").write_text(json.dumps({
    "metrics": metrics,
    "params": PARAMS,
    "model": {"name": "penguin-classifier", "type": "LogisticRegression",
              "path": "artifacts/model.pkl", "config": {"C": PARAMS["C"]}},
    "dataset": DATA,
}, indent=2, default=float))
print("Saved artifacts/model.pkl and artifacts/results.json")
