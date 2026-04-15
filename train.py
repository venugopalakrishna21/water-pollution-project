"""
train.py — XGBoost training pipeline for wastewater quality classification
Team Pootugallu (CINTEL & NWC)

Trains an XGBoostClassifier with StandardScaler preprocessing.
Saves model.pkl and scaler.pkl for production inference.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier


FEATURES = ["pH", "TDS", "DO", "Temperature", "BOD", "COD"]
LABEL_MAP = {"Critical": 0, "Moderate": 1, "Safe": 2}
REVERSE_MAP = {v: k for k, v in LABEL_MAP.items()}


def main():
    # ── Load data ──────────────────────────────────────────
    print("[*] Loading wastewater.csv...")
    df = pd.read_csv("wastewater.csv")
    print(f"   Rows: {len(df)}  |  Columns: {list(df.columns)}")

    X = df[FEATURES].values
    y = df["Label"].map(LABEL_MAP).values

    # ── Train/Test split ───────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── Scaling ────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, "scaler.pkl")
    print("[OK] Scaler saved -> scaler.pkl")

    # ── Compute balanced class weights ─────────────────────
    classes, counts = np.unique(y_train, return_counts=True)
    total = len(y_train)
    n_classes = len(classes)
    weight_dict = {
        int(cls): total / (n_classes * count)
        for cls, count in zip(classes, counts)
    }
    sample_weights = np.array([weight_dict[int(label)] for label in y_train])
    print(f"   Class weights: {weight_dict}")

    # ── Train XGBoost ──────────────────────────────────────
    print("\n[*] Training XGBoostClassifier...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        use_label_encoder=False,
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train_scaled, y_train, sample_weight=sample_weights)
    joblib.dump(model, "model.pkl")
    print("[OK] Model saved -> model.pkl")

    # ── Evaluation ─────────────────────────────────────────
    y_pred = model.predict(X_test_scaled)
    target_names = [REVERSE_MAP[i] for i in sorted(REVERSE_MAP)]

    print("\n" + "=" * 60)
    print("  CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=target_names))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("=" * 60)

    # ── Feature importances ────────────────────────────────
    importances = model.feature_importances_
    print("\n[*] Feature Importances:")
    for feat, imp in sorted(zip(FEATURES, importances), key=lambda x: -x[1]):
        bar = "#" * int(imp * 50)
        print(f"   {feat:>12s}  {imp:.4f}  {bar}")

    print("\n[OK] Training complete. Ready for deployment.")


if __name__ == "__main__":
    main()
