"""Second domain: a drug-metaboliser phenotype read from an on-treatment metabolic ratio.

    python benchmark_pk.py --reps 50 --out results_pk

Setting (pharmacogenetic prodrug analogue): the latent trait M is metaboliser capacity
(1 = normal metaboliser, 60%; 0 = poor, 40%), fixed by genotype before exposure. The drug's
benefit is gated by M: tau = 0.5 + 5 M (a prodrug that needs activation).
The observed phenotype comes from a urinary metabolic ratio measured on treatment:
    log MR = -1 + 2.5 (1 - M) + 1.2 log D + e,     e ~ N(0, 0.7)
where D is the plasma concentration of an enzyme inhibitor (phenoconversion). The
binary label is "normal metaboliser" if log MR < 0.25; the continuous modifier is -log MR.
Label mechanisms (as in the equol benchmark):
    true        the label is the genotype itself
    confounded  inhibitor exposure depends on SES-like covariates, not on treatment
    post        the treatment raises inhibitor exposure (co-prescription), so the label
                is a descendant of treatment
Prognostic arm: normal metabolisers score `prog` points higher when untreated.
Covariates, confounded treatment and baseline outcome come from simulate.py.
Metrics: label contrast vs true contrast (AIPW), ATE coverage, Spearman and sqrt-PEHE of
BCF and KG-CF given the binary label or the continuous ratio as modifier, and the
diagnostic (logistic regression of the label on log D).
"""
import argparse, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from simulate import simulate, COVARIATES
import pipeline as P

warnings.filterwarnings("ignore")
BASE = [c for c in COVARIATES if c not in ("EQP", "ENLH")]


def make(n, seed, label, prog):
    d = simulate(n, seed=seed)                          # covariates, T, mu0 (EQP/ENLH unused)
    rng = np.random.default_rng(50_000 + seed)
    M = rng.binomial(1, 0.6, n)                         # normal metaboliser by genotype
    tau = 0.5 + 5.0 * M
    T = d["T"].values
    y = np.clip(d.mu0_true.values + prog * M + tau * T + rng.normal(0, 13, n), 0, 105)
    ses = (d.pir.values - d.pir.mean()) / d.pir.std()
    aT, b = (1.0, 0.3) if label == "post" else (0.0, 0.8)
    logD = aT * (T - T.mean()) + b * ses + rng.normal(0, 1, n)
    logMR = -1 + 2.5 * (1 - M) + 1.2 * logD + rng.normal(0, 0.7, n)
    lab = M.copy() if label == "true" else (logMR < 0.25).astype(int)
    cont = -(-1 + 2.5 * (1 - M)) if label == "true" else -logMR
    out = d[BASE].copy()
    out["label"], out["cont"], out["M"], out["T"], out["y"], out["tau"], out["logD"] = lab, cont, M, T, y, tau, logD
    return out


def one_run(n, seed, label, prog):
    tr, te = make(n, seed, label, prog), make(5000, 10_000 + seed, label, prog)
    res = dict(label=label, prog=prog, seed=seed, label_prev=tr.label.mean(), agreement=(tr.label == tr.M).mean())
    X = tr[BASE + ["label"]].values
    T, y = tr["T"].values, tr["y"].values
    psi = P.crossfit_nuisances(X, T, y, seed=seed)["psi"]
    ate, se = P.aipw_ate(psi)
    res.update(ate_bias=ate - tr.tau.mean(), ate_cover=float(abs(ate - tr.tau.mean()) < 1.96 * se))
    true_c = tr.tau[tr.M == 1].mean() - tr.tau[tr.M == 0].mean()
    e1, s1 = P.aipw_ate(psi[tr.label.values == 1]); e0, s0 = P.aipw_ate(psi[tr.label.values == 0])
    res.update(true_contrast=true_c, label_contrast=e1 - e0, contrast_bias=e1 - e0 - true_c,
               contrast_cover=float(abs(e1 - e0 - true_c) < 1.96 * np.hypot(s1, s0)))
    for mod in ("label", "cont"):
        cols = BASE + [mod]
        midx = [cols.index(c) for c in ("age", "female", "diabetes", "bmi", "edu_college", mod)]
        mods = P.fit_learners(tr[cols].values, T, y, seed=seed, which=["BCF", "KG-CausalForest"], modifier_idx=midx)
        for name in ("BCF", "KG-CausalForest"):
            th = np.ravel(mods[name](te[cols].values))
            res[f"rho_{name}_{mod}"] = float(spearmanr(th, te.tau).correlation)
            res[f"pehe_{name}_{mod}"] = float(np.sqrt(np.mean((th - te.tau.values) ** 2)))
    f = sm.Logit(tr.label.values, sm.add_constant(tr.logD.values)).fit(disp=0)
    res.update(diag_or=float(np.exp(f.params[1])), diag_reject=float(f.pvalues[1] < 0.05))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--n", type=int, default=2600)
    ap.add_argument("--out", default="results_pk")
    ap.add_argument("--progs", type=float, nargs="*", default=[0.0, 10.0])
    a = ap.parse_args()
    Path(a.out).mkdir(exist_ok=True)
    rows = []
    for prog in a.progs:
        for label in ("true", "confounded", "post"):
            for s in range(a.reps):
                t0 = time.time()
                rows.append(one_run(a.n, s, label, prog))
                print(f"prog={prog} {label} rep {s} done in {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(Path(a.out) / "pk_raw.csv", index=False)
    R = pd.DataFrame(rows)
    S = R.drop(columns="seed").groupby(["prog", "label"], sort=False).mean().T
    S.to_csv(Path(a.out) / "pk_summary.csv")
    print(S.round(3).to_string())
