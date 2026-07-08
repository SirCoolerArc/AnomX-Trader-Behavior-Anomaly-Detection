import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common.io import load_config, resolve, log

CFG = load_config()
SEED = CFG["modeling"]["random_seed"]
ART = resolve(CFG["streaming"]["artifacts_dir"])
# Spec-named artifact (fitted scaler+model pipeline) at the repo root's models/.
IF_PKL = resolve("models/isolation_forest.pkl")
NON_FEATURE = {"user_id", "is_anomalous", "anomaly_type"}


def main():
    df = pd.read_csv(resolve(CFG["modeling"]["user_features_path"]))
    feat_cols = [c for c in df.columns if c not in NON_FEATURE]
    assert "is_anomalous" not in feat_cols and "anomaly_type" not in feat_cols
    X = df[feat_cols].to_numpy(dtype=float)

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    model = IsolationForest(n_estimators=200, contamination=0.05, random_state=SEED)
    model.fit(Xs)

    ART.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ART / "model.joblib")
    joblib.dump(scaler, ART / "scaler.joblib")
    (ART / "feature_cols.json").write_text(json.dumps(feat_cols, indent=2))
    log("export_model", f"Saved model+scaler+{len(feat_cols)} feature cols -> {ART}")

    # Also save the spec-named single artifact: a fitted Pipeline (scaler + model)
    # equivalent to the two-file split above (the Pipeline scales internally, so
    # it is fit on the RAW feature matrix). Bundled with the feature order.
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("iforest", IsolationForest(n_estimators=200, contamination=0.05, random_state=SEED)),
    ]).fit(X)
    IF_PKL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "feature_cols": feat_cols}, IF_PKL)
    log("export_model", f"Saved fitted pipeline -> {IF_PKL}")


if __name__ == "__main__":
    main()
