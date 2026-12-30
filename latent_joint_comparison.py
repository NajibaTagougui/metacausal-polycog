"""Can a modified latent-class specification survive a treatment-dependent biomarker?

    python latent_joint_comparison.py --reps 50 --out results_latent_joint

latent_class_comparison.py fits a mixture to the biomarkers alone and regresses the AIPW
pseudo-outcome on the posterior P(producer | biomarkers). When exposure shifts the
biomarkers, that posterior is a descendant of treatment, and Proposition 3's selection
term enters. Here we fit, by EM, a JOINT latent-class model of biomarkers and outcome:

    M ~ Bernoulli(pi)
    B = (log daidzein, log equol) | M = m, T = t  ~  N2(mean[m, t], Sigma[m])
    Y | M = m, T, X                                ~  N(a_m + b_m T + g'X + d'(T X), s^2)

The trait contrast is b_1 - b_0 + d'(E[X | M = 1] - E[X | M = 0]), with the class-specific
covariate means weighted by the posterior. Two measurement models are compared:
    invariant     mean[m, t] = mean[m]      (exposure assumed not to move the biomarkers)
    arm-specific  mean[m, t] free           (exposure may move the biomarkers in each class)
Scenarios and seeds match latent_class_comparison.py. No bootstrap: we report bias,
empirical SD and RMSE over replicates.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal as mvn
from sklearn.mixture import GaussianMixture
from simulate import simulate, COVARIATES

XCOLS = [c for c in COVARIATES if c not in ("EQP",)]   # the observed label is not used


def fit_joint(B, Y, T, X, arm_specific, seed, iters=300, tol=1e-7):
    n = len(Y)
    gm = GaussianMixture(2, covariance_type="full", n_init=3, random_state=seed).fit(B)
    corr = [c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]) for c in gm.covariances_]
    r1 = gm.predict_proba(B)[:, int(np.argmax(corr))]          # start: producers = equol tracks daidzein
    D = np.column_stack([np.ones(n), T, X, T[:, None] * X])     # shared part of the outcome model
    ll_old = -np.inf
    for _ in range(iters):
        R = np.column_stack([1 - r1, r1])
        pi = r1.mean()
        # measurement model
        mu, S = {}, {}
        for m in (0, 1):
            w = R[:, m]
            for t in (0, 1):
                idx = (T == t) if arm_specific else np.ones(n, bool)
                mu[m, t] = np.average(B[idx], axis=0, weights=w[idx])
            res = B - np.array([mu[m, t] for t in T])
            S[m] = (w[:, None] * res).T @ res / w.sum() + 1e-6 * np.eye(2)
        # outcome model: stacked weighted least squares, class shifts in intercept and slope on T
        Z = np.vstack([np.column_stack([np.zeros(n), np.zeros(n), D]),
                       np.column_stack([np.ones(n), T, D])])
        yy, ww = np.concatenate([Y, Y]), np.concatenate([1 - r1, r1])
        beta = np.linalg.solve(Z.T @ (ww[:, None] * Z) + 1e-8 * np.eye(Z.shape[1]), Z.T @ (ww * yy))
        f0, f1 = D @ beta[2:], D @ beta[2:] + beta[0] + beta[1] * T
        s2 = np.sum((1 - r1) * (Y - f0) ** 2 + r1 * (Y - f1) ** 2) / n
        # E-step
        l = np.column_stack([
            np.log(1 - pi) + mvn.logpdf(B - np.array([mu[0, t] for t in T]), cov=S[0]) - (Y - f0) ** 2 / (2 * s2),
            np.log(pi) + mvn.logpdf(B - np.array([mu[1, t] for t in T]), cov=S[1]) - (Y - f1) ** 2 / (2 * s2)])
        lmax = l.max(1, keepdims=True)
        ll = float(np.sum(lmax.ravel() + np.log(np.exp(l - lmax).sum(1))))
        r1 = np.exp(l[:, 1] - lmax.ravel()) / np.exp(l - lmax).sum(1)
        if ll - ll_old < tol * abs(ll):
            break
        ll_old = ll
    k = X.shape[1]
    d = beta[2 + 2 + k:]                                         # T x X coefficients
    xbar1 = np.average(X, axis=0, weights=r1); xbar0 = np.average(X, axis=0, weights=1 - r1)
    return beta[1] + d @ (xbar1 - xbar0), r1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--n", type=int, default=2600)
    ap.add_argument("--out", default="results_latent_joint")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    SCEN = [("trait gates effect only", 0.0), ("prognostic trait, +10", 10.0), ("prognostic trait, -10", -10.0)]
    rows = []
    for scen, tb in SCEN:
        for label in ["confounded", "post"]:
            for s in range(a.reps):
                tr = simulate(a.n, seed=s, label=label, trait_baseline=tb)
                X = tr[XCOLS].values.astype(float)
                X = (X - X.mean(0)) / X.std(0)
                B, Y, T = tr[["log_daidzein", "log_equol"]].values, tr["y"].values, tr["T"].values.astype(float)
                true_c = tr.tau_true[tr.EQP_true == 1].mean() - tr.tau_true[tr.EQP_true == 0].mean()
                row = dict(scenario=scen, label=label, seed=s, true_contrast=true_c)
                for name, arm in (("invariant", False), ("arm_specific", True)):
                    c, r1 = fit_joint(B, Y, T, X, arm, s)
                    row[f"{name}_contrast"] = c
                    row[f"{name}_post_shift"] = float(r1[T == 1].mean() - r1[T == 0].mean())
                rows.append(row)
            print(scen, label, flush=True)
            pd.DataFrame(rows).to_csv(out / "latent_joint_raw.csv", index=False)
    D = pd.DataFrame(rows)
    for name in ("invariant", "arm_specific"):
        D[f"{name}_bias"] = D[f"{name}_contrast"] - D.true_contrast
    g = D.groupby(["scenario", "label"], sort=False)
    S = pd.concat({f"{nm}_{st}": getattr(g[f"{nm}_bias"], st)() for nm in ("invariant", "arm_specific")
                   for st in ("mean", "std")}, axis=1)
    for nm in ("invariant", "arm_specific"):
        S[f"{nm}_rmse"] = g[f"{nm}_bias"].apply(lambda b: float(np.sqrt(np.mean(b ** 2))))
        S[f"{nm}_mcse"] = S[f"{nm}_std"] / np.sqrt(a.reps)
    S.to_csv(out / "latent_joint_summary.csv")
    pd.set_option("display.width", 220)
    print(S.round(3).to_string())
