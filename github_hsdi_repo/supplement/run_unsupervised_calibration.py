import glob, os, re
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.mixture import GaussianMixture

RUNS_DIR = "autodl-fs/hagde_mtlt_cada/results/hsdi_supplement_formal_v1/cross_attack/runs"
OUT_CSV = "autodl-fs/hagde_mtlt_cada/results/hsdi_supplement_formal_v1/cross_attack/unsupervised_calibration_summary.csv"

def eval_thr(y, s, thr):
    pred = (s >= thr).astype(int)
    return {
        "thr": float(thr),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "Prec": float(precision_score(y, pred, zero_division=0)),
        "Rec": float(recall_score(y, pred, zero_division=0)),
        "Pass": float((pred[y == 0] == 0).mean()),
    }

def otsu_threshold_1d(vals, n_bins=256):
    hist, edges = np.histogram(vals, bins=n_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w1 = np.cumsum(hist)
    w2 = np.cumsum(hist[::-1])[::-1]
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    var_between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    idx = int(np.argmax(var_between))
    return float(centers[idx])

rows = []
for path in sorted(glob.glob(os.path.join(RUNS_DIR, "*.npz"))):
    fname = os.path.basename(path).replace(".npz", "")
    m = re.match(r"(.+)__s(\d+)$", fname)
    transfer, seed = m.group(1), int(m.group(2))
    d = np.load(path, allow_pickle=True)
    y = d["y"].astype(int)
    s = d["STACK_PROB"].astype(float)
    src_thr = float(np.ravel(d["STACK_PROB_threshold"])[0])
    auc = float(roc_auc_score(y, s))

    # 1. Source static
    r_src = eval_thr(y, s, src_thr)

    # Logit transform for compressed score distributions
    eps = 1e-6
    s_clip = np.clip(s, eps, 1.0 - eps)
    logits = np.log(s_clip / (1.0 - s_clip))

    # 2. Unsupervised Logit-2GMM (zero target labels)
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=seed, n_init=5)
    gmm.fit(logits.reshape(-1, 1))
    adv_c = int(np.argmax(gmm.means_.ravel()))
    post = gmm.predict_proba(logits.reshape(-1, 1))[:, adv_c]
    gmm_pred = (post >= 0.5).astype(int)
    gmm_thr = float(s[gmm_pred == 1].min()) if gmm_pred.sum() > 0 else 1.0
    r_gmm = eval_thr(y, s, gmm_thr)

    # 3. Unsupervised Logit-Otsu (zero target labels, deterministic)
    otsu_z = otsu_threshold_1d(logits)
    otsu_thr = float(1.0 / (1.0 + np.exp(-otsu_z)))
    r_otsu = eval_thr(y, s, otsu_thr)

    # 4. Normal-traffic Quantile Calibration (20% normal calibration buffer, 80% normal + all adv test)
    rng = np.random.default_rng(seed)
    norm_idx = np.where(y == 0)[0]
    adv_idx = np.where(y == 1)[0]
    q_res = {}
    for q in (0.90, 0.95, 0.99):
        ms = []
        for _ in range(20):
            perm = rng.permutation(norm_idx)
            n_cal = max(1, int(0.2 * len(norm_idx)))
            cal_idx, test_norm = perm[:n_cal], perm[n_cal:]
            thr_q = float(np.quantile(s[cal_idx], q))
            t_idx = np.concatenate([test_norm, adv_idx])
            ms.append(eval_thr(y[t_idx], s[t_idx], thr_q))
        q_res[q] = {k: float(np.mean([x[k] for x in ms])) for k in ms[0]}

    # 5. Oracle upper bound
    cands = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 300)))
    r_ora = max((eval_thr(y, s, t) for t in cands), key=lambda x: x["F1"])

    rows.append({
        "transfer": transfer, "seed": seed, "AUC": auc,
        "Src_F1": r_src["F1"],
        "GMM_F1": r_gmm["F1"], "GMM_Pass": r_gmm["Pass"],
        "Otsu_F1": r_otsu["F1"], "Otsu_Pass": r_otsu["Pass"],
        "Q90_F1": q_res[0.90]["F1"], "Q90_Pass": q_res[0.90]["Pass"],
        "Q95_F1": q_res[0.95]["F1"], "Q95_Pass": q_res[0.95]["Pass"],
        "Q99_F1": q_res[0.99]["F1"], "Q99_Pass": q_res[0.99]["Pass"],
        "Oracle_F1": r_ora["F1"],
    })

df = pd.DataFrame(rows)
summary = df.groupby("transfer", as_index=False).mean(numeric_only=True).drop(columns=["seed"])
summary.to_csv(OUT_CSV, index=False)
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 180)
print(summary.round(4).to_string(index=False))
print("\nSaved to:", OUT_CSV)
