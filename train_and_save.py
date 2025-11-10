# train_and_save.py
import os
import sys
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

# === CONFIG ===
DATA_DIR = "data" # your folder
MODEL_DIR = "models"
RANDOM_STATE = 42
TEST_SIZE = 0.20

# === helper to find csv ===
def find_csv_in_dir(d):
    if not os.path.isdir(d):
        return None
    files = [f for f in os.listdir(d) if f.lower().endswith(".csv")]
    if not files:
        return None
    # Prefer obvious names
    for name in ["diabetes.csv", "data.csv", "diabetes_data.csv", "Diabetes.csv"]:
        if name in files:
            return os.path.join(d, name)
    # otherwise return first csv
    return os.path.join(d, files[0])

def find_target_column(df):
    candidates = ["Outcome", "outcome", "Target", "target", "diabetes", "Diabetes", "class", "Class", "Label", "label"]
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: if last column is binary-ish, use last column
    lastcol = df.columns[-1]
    return lastcol

def main():
    csv_path = find_csv_in_dir(DATA_DIR)
    if csv_path is None:
        print(f"ERROR: no CSV found inside '{DATA_DIR}'. Make sure the dataset CSV is placed there.")
        sys.exit(1)

    print("Loading dataset:", csv_path)
    df = pd.read_csv(csv_path)
    print("Columns:", list(df.columns))

    target_col = None
    # common explicit check
    for possible in ["Outcome", "outcome", "Target", "target", "diabetes", "Diabetes", "class", "Class", "Label", "label"]:
        if possible in df.columns:
            target_col = possible
            break
    if target_col is None:
        # fallback heuristics
        target_col = find_target_column(df)
        print(f"No canonical target column found; using fallback column: '{target_col}'")

    if target_col not in df.columns:
        print("ERROR: chosen target column not present:", target_col)
        sys.exit(1)

    # build X,y
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # If y is not numeric, try to convert
    if y.dtype == object:
        try:
            y = y.astype(int)
        except Exception:
            # try mapping unique values to 0/1
            uniq = sorted(y.unique())
            mapping = {uniq[i]: i for i in range(len(uniq))}
            y = y.map(mapping)
            print("Mapped target values using:", mapping)

    print("Feature shape:", X.shape, "Target distribution:")
    print(y.value_counts(dropna=False))

    # train/test split
    stratify_arg = y if (len(y.unique()) <= 10) else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify_arg)

    # scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # train model
    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train_scaled, y_train)

    # evaluate
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy on test set: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    # save artifacts
    os.makedirs(MODEL_DIR, exist_ok=True)
    scaler_path = os.path.join(MODEL_DIR, "scaler.joblib")
    model_path = os.path.join(MODEL_DIR, "model.joblib")
    joblib.dump(scaler, scaler_path)
    joblib.dump(model, model_path)
    print("Saved scaler ->", scaler_path)
    print("Saved model  ->", model_path)
    print("DONE")

if __name__ == "__main__":
    main()
