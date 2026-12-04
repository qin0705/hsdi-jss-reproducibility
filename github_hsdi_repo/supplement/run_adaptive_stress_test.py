import argparse, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path("autodl-fs/hagde_mtlt_cada/hsdi_supplement_v1").resolve()))
import formal_core as fc
import legacy_core as core
import supplement as sup

FORMAL = Path("/autodl-fs/data/hagde_mtlt_cada/results/hsdi_finish_formal_v1")
WORK = Path("autodl-fs/hagde_mtlt_cada").resolve()
PROJECT = Path("/autodl-fs/data/hagde_original_full/hagDe")
OUT_CSV = Path("autodl-fs/hagde_mtlt_cada/results/hsdi_supplement_formal_v1/adaptive_stress_test.csv")

TARGET_DATASETS = ["AdvDroidZero-Drebin", "BagAmmo-MaP"]
BUDGETS = [0, 5, 20, 50, 100, 200]
SEED = 42

args = argparse.Namespace(project=PROJECT, work=WORK, formal=FORMAL, n_jobs=4, out=OUT_CSV.parent)
settings = sup.model_args(args, bins=64, coordinate_k=512)

def fisher_top_k(X_csr, y, k=512):
    X_pos = X_csr[y == 1]
    X_neg = X_csr[y == 0]
    m1 = np.asarray(X_pos.mean(axis=0)).ravel()
    m0 = np.asarray(X_neg.mean(axis=0)).ravel()
    v1 = np.asarray(X_pos.power(2).mean(axis=0)).ravel() - m1 ** 2
    v0 = np.asarray(X_neg.power(2).mean(axis=0)).ravel() - m0 ** 2
    score = (m1 - m0) ** 2 / (np.maximum(v1, 0.0) + np.maximum(v0, 0.0) + 1e-8)
    k = min(k, X_csr.shape[1])
    return np.argsort(score)[::-1][:k]

def fit_experts(X_csr, ds_view, y, seed):
    h_clf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=4)
    h_clf.fit(ds_view, y)

    u_scaler = MaxAbsScaler()
    X_u = u_scaler.fit_transform(X_csr)
    u_clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=seed)
    u_clf.fit(X_u, y)

    top_idx = fisher_top_k(X_csr, y, 512)
    X_y = X_csr[:, top_idx].toarray()
    y_clf = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=4)
    y_clf.fit(X_y, y)
    return h_clf, u_scaler, u_clf, top_idx, y_clf

def predict_experts(X_csr, ds_view, h_clf, u_scaler, u_clf, top_idx, y_clf):
    p_h = h_clf.predict_proba(ds_view)[:, 1]
    p_u = u_clf.predict_proba(u_scaler.transform(X_csr))[:, 1]
    p_y = y_clf.predict_proba(X_csr[:, top_idx].toarray())[:, 1]
    return p_h, p_u, p_y

rows = []
for name in TARGET_DATASETS:
    raw, y, groups, dev, _, _ = fc.load_dataset(settings, name)
    raw_csr = sparse.csr_matrix(raw, dtype=np.float32)
    raw_csr.eliminate_zeros()
    d_view, s_view = core.build_views(raw, 64)
    ds_all = np.nan_to_num(np.column_stack((d_view, s_view)).astype(np.float32))
    print(f"[{name}] shape={raw_csr.shape}, running 5-fold white-box adaptive stress test...", flush=True)

    for fold in range(1, 6):
        tr, va = sup.formal_fold_positions(args, name, dev, SEED, fold)
        X_tr, y_tr, g_tr = raw_csr[tr], y[tr], groups[tr]
        ds_tr = ds_all[tr]

        # Inner 3-fold GroupKFold OOF for Meta-LR
        oof = np.zeros((len(tr), 3), dtype=np.float64)
        gkf = GroupKFold(n_splits=3)
        for itr, iva in gkf.split(ds_tr, y_tr, g_tr):
            m = fit_experts(X_tr[itr], ds_tr[itr], y_tr[itr], SEED + fold)
            ph, pu, py = predict_experts(X_tr[iva], ds_tr[iva], *m)
            oof[iva] = np.column_stack((ph, pu, py))

        meta_scaler = StandardScaler()
        meta_clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=SEED + fold)
        meta_clf.fit(meta_scaler.fit_transform(oof), y_tr)

        # Fit final experts on full training fold
        h_clf, u_scaler, u_clf, top_idx, y_clf = fit_experts(X_tr, ds_tr, y_tr, SEED + fold)
        w_u = u_clf.coef_.ravel()
        # Normal-class median/mean baseline for reverting targeted features
        norm_mean = np.asarray(X_tr[y_tr == 0].mean(axis=0)).ravel()

        # Select adversarial samples in validation fold
        va_adv = va[y[va] == 1]
        X_adv_orig = raw_csr[va_adv].tolil()
        X_adv_scaled = u_scaler.transform(raw_csr[va_adv])

        # Compute per-sample positive contribution to white-box sparse expert U (and boost Top-512 Fisher coords)
        top_mask = np.zeros(raw_csr.shape[1], dtype=np.float32)
        top_mask[top_idx] = 1.0

        for B in BUDGETS:
            X_mod = X_adv_orig.copy()
            if B > 0:
                for i in range(len(va_adv)):
                    row_s = X_adv_scaled.getrow(i)
                    cols = row_s.indices
                    if len(cols) == 0:
                        continue
                    # Contribution of active coordinates toward adversarial class
                    contrib = row_s.data * w_u[cols]
                    # Prioritize positive-contributing features (tie-break by Fisher top-512 membership)
                    pos_mask = contrib > 0
                    cand_cols = cols[pos_mask]
                    cand_scores = contrib[pos_mask] * (1.0 + 0.5 * top_mask[cand_cols])
                    if len(cand_cols) == 0:
                        continue
                    order = np.argsort(cand_scores)[::-1][:B]
                    for c in cand_cols[order]:
                        X_mod[i, c] = 0.0  # suppress adversarial feature back to sparse zero baseline
            X_mod_csr = X_mod.tocsr()
            X_mod_csr.eliminate_zeros()
            d_m, s_m = core.build_views(X_mod_csr if sparse.issparse(raw) else X_mod_csr.toarray(), 64)
            ds_m = np.nan_to_num(np.column_stack((d_m, s_m)).astype(np.float32))

            ph, pu, py = predict_experts(X_mod_csr, ds_m, h_clf, u_scaler, u_clf, top_idx, y_clf)
            p_meta = meta_clf.predict_proba(meta_scaler.transform(np.column_stack((ph, pu, py))))[:, 1]

            rows.append({
                "dataset": name, "fold": fold, "L0_budget": B,
                "Rec_U_SparseLR": float((pu >= 0.5).mean()),
                "Rec_Y_ExtraTrees": float((py >= 0.5).mean()),
                "Rec_H_DualViewRF": float((ph >= 0.5).mean()),
                "Rec_HSDI_Meta": float((p_meta >= 0.5).mean()),
            })

df = pd.DataFrame(rows)
summary = df.groupby(["dataset", "L0_budget"], as_index=False)[
    ["Rec_U_SparseLR", "Rec_Y_ExtraTrees", "Rec_H_DualViewRF", "Rec_HSDI_Meta"]
].mean()
summary.to_csv(OUT_CSV, index=False)
print("\n=== White-Box Coordinate-Aware Adaptive Stress Test (5-Fold Mean Recall) ===")
print(summary.round(4).to_string(index=False))
print("\nSaved to:", OUT_CSV)
