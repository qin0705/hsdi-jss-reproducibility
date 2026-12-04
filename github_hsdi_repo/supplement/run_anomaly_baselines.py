import argparse, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path("autodl-fs/hagde_mtlt_cada/hsdi_supplement_v1").resolve()))
import formal_core as fc
import legacy_core as core
import supplement as sup

FORMAL = Path("/autodl-fs/data/hagde_mtlt_cada/results/hsdi_finish_formal_v1")
WORK = Path("autodl-fs/hagde_mtlt_cada").resolve()
PROTOCOL = json.loads(Path("autodl-fs/hagde_mtlt_cada/results/hsdi_supplement_formal_v1/protocol.json").read_text())
DATASETS = PROTOCOL["datasets"]
SEEDS = PROTOCOL["seeds_main_and_cross"]
OUT_CSV = Path("autodl-fs/hagde_mtlt_cada/results/hsdi_supplement_formal_v1/anomaly_baselines_summary.csv")

PROJECT = None
for cand in [
    Path("autodl-fs/hagde_original_full"), Path("autodl-fs/hagde_original_full/hagDe"),
    Path("autodl-fs/hagde_original_full/hagDe"),
    Path("autodl-fs/hagde_original_full"),
    Path("autodl-tmp/hagde_innovation_v7"),
]:
    if (cand / "dataset" / "HIV_CW" / "test_sample" / "mamadroid_package" / "mamadroid_RF_test.npy").exists():
        PROJECT = cand.resolve()
        break
if PROJECT is None:
    raise FileNotFoundError("Cannot locate project folder containing dataset/AdvDroidZero")
print("PROJECT:", PROJECT, flush=True)

args = argparse.Namespace(project=PROJECT, work=WORK, formal=FORMAL, n_jobs=4, out=OUT_CSV.parent)
settings = sup.model_args(args, bins=64, coordinate_k=512)

def eval_scores(y_va, s_va, thr):
    pred = (s_va >= thr).astype(int)
    return {
        "Accuracy": float(accuracy_score(y_va, pred)),
        "F1": float(f1_score(y_va, pred, zero_division=0)),
        "Precision": float(precision_score(y_va, pred, zero_division=0)),
        "Recall": float(recall_score(y_va, pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_va, s_va)),
        "Pass": float((pred[y_va == 0] == 0).mean()),
    }

all_rows = []
for name in DATASETS:
    raw, y, groups, dev, _, _ = fc.load_dataset(settings, name)
    d_view, s_view = core.build_views(raw, 64)
    X_all = np.nan_to_num(np.column_stack((d_view, s_view)).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    print(f"[{name}] shape={X_all.shape}", flush=True)

    for seed in SEEDS:
        for fold in range(1, 6):
            tr, va = sup.formal_fold_positions(args, name, dev, seed, fold)
            scaler = StandardScaler()
            X_tr_norm = scaler.fit_transform(X_all[tr][y[tr] == 0])
            X_va = scaler.transform(X_all[va])
            y_va = y[va]

            # 1. Isolation Forest (fit only on normal samples in training fold)
            iforest = IsolationForest(n_estimators=200, random_state=seed + fold, n_jobs=4)
            iforest.fit(X_tr_norm)
            s_tr_if = -iforest.score_samples(X_tr_norm)
            s_va_if = -iforest.score_samples(X_va)
            thr_if = float(np.quantile(s_tr_if, 0.95))
            all_rows.append({"dataset": name, "method": "IsolationForest", "seed": seed, "fold": fold, **eval_scores(y_va, s_va_if, thr_if)})

            # 2. MLP Autoencoder (fit only on normal samples in training fold, MSE anomaly score)
            ae = MLPRegressor(
                hidden_layer_sizes=(128, 32, 128),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                batch_size=min(64, max(8, len(X_tr_norm) // 4)),
                max_iter=80,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=seed + fold,
            )
            ae.fit(X_tr_norm, X_tr_norm)
            s_tr_ae = np.mean((X_tr_norm - ae.predict(X_tr_norm)) ** 2, axis=1)
            s_va_ae = np.mean((X_va - ae.predict(X_va)) ** 2, axis=1)
            thr_ae = float(np.quantile(s_tr_ae, 0.95))
            all_rows.append({"dataset": name, "method": "MLP_Autoencoder", "seed": seed, "fold": fold, **eval_scores(y_va, s_va_ae, thr_ae)})

df = pd.DataFrame(all_rows)
by_ds = df.groupby(["method", "dataset"], as_index=False)[["Accuracy", "F1", "Precision", "Recall", "ROC-AUC", "Pass"]].mean()
macro = by_ds.groupby("method", as_index=False)[["Accuracy", "F1", "Precision", "Recall", "ROC-AUC", "Pass"]].mean()
by_ds.to_csv(OUT_CSV, index=False)

print("\n=== 15-Scenario Macro Average (Table 3 Additions) ===")
print(macro.round(4).to_string(index=False))
print("\nSaved to:", OUT_CSV)
