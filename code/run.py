# usage: python run.py   or   python run.py e1   (verify, e1, e2, e3, e4)
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression, Ridge, QuantileRegressor
from sklearn.datasets import fetch_california_housing
import statsmodels.api as sm
from robust import irls, gd_huber, objective, huber_loss, huber_psi

RES = "results"
os.makedirs(RES + "/figs", exist_ok=True)
DATA_HOME = os.environ.get("AML_DATA_HOME", "data")
LAMS = np.logspace(-3, 4, 15)
DELTA_C = [0.5, 1.0, 1.345, 2.0, 3.0, 5.0]
plt.rcParams.update({"font.size": 8, "savefig.bbox": "tight"})


def add1(X):
    return np.hstack([np.ones((X.shape[0], 1)), X])


def standardize(Xtr, *others):
    m, s = Xtr.mean(0), Xtr.std(0)
    return [(Z - m) / s for Z in (Xtr,) + others]


def mad_sigma(r):
    return np.median(np.abs(r - np.median(r))) / 0.6745


def make_data(n, p, rng, rho=0.0):
    beta = np.r_[1.0, np.random.default_rng(2026).normal(0.0, 1.0, p)]
    X = rng.normal(size=(n, p))
    if rho:
        X = X @ np.linalg.cholesky(rho ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))).T
    return X, beta[0] + X @ beta[1:] + rng.normal(size=n), beta


def y_outliers(X, y, eps, M, beta, rng):
    y = y.copy()
    y[rng.choice(len(y), int(round(eps * len(y))), replace=False)] += M
    return X, y


def x_outliers(X, y, eps, L, beta, rng):
    X, y = X.copy(), y.copy()
    m = int(round(eps * len(y)))
    idx = rng.choice(len(y), m, replace=False)
    X[idx] += L * beta[1:] / np.linalg.norm(beta[1:])
    y[idx] = beta[0] - X[idx] @ beta[1:] + rng.normal(size=m)
    return X, y


def ols(Xi, y):
    m = LinearRegression().fit(Xi[:, 1:], y)
    return np.r_[m.intercept_, m.coef_]


def ridge(Xi, y, lam):
    m = Ridge(alpha=lam).fit(Xi[:, 1:], y)
    return np.r_[m.intercept_, m.coef_]


def lbfgs_huber(X, y, d):
    fg = lambda b: (np.mean(huber_loss(y - X @ b, d)), -(X.T @ huber_psi(y - X @ b, d)) / len(y))
    return minimize(fg, np.linalg.solve(X.T @ X, X.T @ y), jac=True, method="L-BFGS-B",
                    options=dict(maxiter=100000, ftol=1e-16, gtol=1e-13, maxcor=30)).x


# fit OLS, Ridge, LAD, Huber; lambda and delta are picked with the validation function val
def fit_all(Xi, y, val, max_iter=300, tol_h=1e-10):
    out = {"OLS": ols(Xi, y)}
    bs = [ridge(Xi, y, l) for l in LAMS]
    out["Ridge"] = bs[np.argmin([val(b) for b in bs])]
    out["LAD"] = irls(Xi, y, "lad", tol=1e-10, max_iter=max_iter)["beta"]
    sh = mad_sigma(y - Xi @ out["LAD"])
    hs = [irls(Xi, y, "huber", c * sh, tol=tol_h, max_iter=max_iter) for c in DELTA_C]
    j = np.argmin([val(h["beta"]) for h in hs])
    out["Huber"] = hs[j]["beta"]
    return out, DELTA_C[j] * sh, hs[j]["w"]


def verify():  # Table 1
    rng = np.random.default_rng(0)
    X, y, beta = make_data(500, 10, rng)
    X, y = y_outliers(X, y, 0.1, 50, beta, rng)
    d = sm.datasets.stackloss.load_pandas().data
    Xs = standardize(d[["AIRFLOW", "WATERTEMP", "ACIDCONC"]].to_numpy(float))[0]
    rows = []
    for name, X, y in [("Synthetic", X, y), ("Stack Loss", Xs, d["STACKLOSS"].to_numpy(float))]:
        Xi = add1(X)
        delta = 1.345 * mad_sigma(y - Xi @ irls(Xi, y, "lad")["beta"])
        ref_h = lbfgs_huber(Xi, y, delta)
        q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(X, y)
        ref_l = np.r_[q.intercept_, q.coef_]
        for m, o, ref, loss in [("IRLS-Huber", irls(Xi, y, "huber", delta, tol=1e-14, max_iter=1000), ref_h, "huber"),
                                ("GD-Huber", gd_huber(Xi, y, delta, tol=1e-15, max_iter=500000), ref_h, "huber"),
                                ("IRLS-LAD", irls(Xi, y, "lad", tol=1e-14, max_iter=2000), ref_l, "lad")]:
            fr = objective(Xi, y, ref, loss, delta)
            rows.append({"data": name, "solver": m, "rel_obj_gap": (o["obj"][-1] - fr) / fr,
                         "rel_coef_err": np.linalg.norm(o["beta"] - ref) / np.linalg.norm(ref), "iters": o["iters"]})
    pd.DataFrame(rows).to_csv(RES + "/table1_verify.csv", index=False)
    print(pd.DataFrame(rows))


# E1 (outliers in y) and E4 (outliers in X): error of the 4 methods over 20 seeds
def sweep(name, eps_list, size_list, corrupt, tag):
    rows = []
    for ie, eps in enumerate(eps_list):
        for im, size in enumerate(size_list):
            for s in range(20):
                rng = np.random.default_rng([s, ie, im, tag])
                X, y, beta = make_data(500, 10, rng)
                Xv, yv, _ = make_data(500, 10, rng)
                X, y = corrupt(X, y, eps, size, beta, rng)
                Xv, yv = corrupt(Xv, yv, eps, size, beta, rng)
                Xvi = add1(Xv)
                fits, _, _ = fit_all(add1(X), y, lambda b: np.median(np.abs(yv - Xvi @ b)))
                for m, b in fits.items():
                    rows.append({"eps": eps, "size": size, "method": m, "err": np.linalg.norm(b - beta)})
    df = pd.DataFrame(rows)
    df.to_csv(f"{RES}/{name}.csv", index=False)
    agg = df.groupby(["eps", "size", "method"]).err.agg(["mean", "std"]).reset_index()
    print(agg.pivot_table(index=["eps", "size"], columns="method", values="mean").round(2))
    return agg


# a few readable ticks (1, 2, 5 x 10^k) on a log axis, so labels do not overlap
def log_ticks(axis, lo, hi):
    t = [m * 10.0 ** e for e in range(-3, 7) for m in (1, 2, 5) if lo <= m * 10.0 ** e <= hi]
    if len(t) > 4:
        t = [v for v in t if str(v)[0] == "1"]
    if len(t) > 3:
        t = t[::2]
    axis.set_major_locator(FixedLocator(t))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def plot_two(agg, fix_size, fix_eps, xlabels, titles, file, logx):
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.3))
    for m in ["OLS", "Ridge", "Huber", "LAD"]:
        a = agg[(agg.method == m) & (agg["size"] == fix_size)]
        b = agg[(agg.method == m) & (agg.eps == fix_eps)]
        for k, (x, g) in enumerate([(a.eps, a), (b["size"], b)]):
            ax[k].plot(x, g["mean"], "o-", ms=3, label=m)
            ax[k].fill_between(x, g["mean"] - g["std"], g["mean"] + g["std"], alpha=.2)
    for k in range(2):
        ax[k].set_yscale("log")
        ax[k].set_xlabel(xlabels[k])
        ax[k].set_title(titles[k])
    if logx:
        ax[1].set_xscale("log")
        log_ticks(ax[1].xaxis, *ax[1].get_xlim())
    for k in range(2):
        log_ticks(ax[k].yaxis, *ax[k].get_ylim())
    ax[0].set_ylabel("‖β̂ − β*‖₂")
    fig.tight_layout()
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.1))
    fig.savefig(f"{RES}/figs/{file}")


def e1():
    agg = sweep("e1_sweep", [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4], [5, 10, 50, 100], y_outliers, 0)
    plot_two(agg, 50, 0.1, ["outlier fraction ε", "outlier magnitude M (units of σ)"],
             ["(a) M = 50σ", "(b) ε = 0.1"], "e1_curves.pdf", True)


def e4():
    agg = sweep("e4_leverage", [0.05, 0.1, 0.2], [5, 10, 50], x_outliers, 4)
    plot_two(agg, 10, 0.1, ["fraction of bad leverage points ε", "leverage shift L (feature std.)"],
             ["(a) L = 10", "(b) ε = 0.1"], "e4_leverage.pdf", True)


def e2(tol=1e-8):  # IRLS vs GD, both stop at (f - f*)/f* <= 1e-8
    data = []
    for name, n, p, rho in [("n=500, p=10", 500, 10, 0), ("n=20k, p=10", 20000, 10, 0),
                            ("n=20k, p=200", 20000, 200, 0), ("n=20k, p=10, ρ=0.99", 20000, 10, 0.99)]:
        rng = np.random.default_rng(7)
        X, y, beta = make_data(n, p, rng, rho)
        X, y = y_outliers(X, y, 0.1, 50, beta, rng)
        data.append((name, add1(X), y))
    c = fetch_california_housing(data_home=DATA_HOME)
    idx = np.random.default_rng(0).permutation(len(c.target))[:int(0.6 * len(c.target))]
    data.append(("California", add1(standardize(c.data[idx])[0]), c.target[idx]))

    rows = []
    fig, ax = plt.subplots(2, 5, figsize=(7.4, 3.3), sharey=True)
    for j, (name, X, y) in enumerate(data):
        n, p1 = X.shape
        d = 1.345 * mad_sigma(y - X @ irls(X, y, "lad", tol=1e-10, max_iter=300)["beta"])
        f_star = min(objective(X, y, lbfgs_huber(X, y, d), "huber", d),
                     irls(X, y, "huber", d, tol=1e-15, max_iter=2000)["obj"][-1])
        for m in ["IRLS", "GD"]:
            runs = []
            for _ in range(3):  # take the run with the median time
                if m == "IRLS":
                    runs.append(irls(X, y, "huber", d, tol=tol, f_star=f_star, max_iter=1000))
                else:
                    runs.append(gd_huber(X, y, d, tol=tol, f_star=f_star, max_iter=300000))
            o = sorted(runs, key=lambda r: r["time"][-1])[1]
            gap = np.maximum((o["obj"] - f_star) / f_star, 1e-13)
            k = np.argmax(gap <= tol)
            rows.append({"setting": name, "cond_X": np.linalg.cond(X), "solver": m, "iters": k,
                         "time_ms": 1e3 * o["time"][k],
                         "flops_per_iter": 2 * n * p1 ** 2 + p1 ** 3 / 3 + 4 * n * p1 if m == "IRLS" else 4 * n * p1})
            ax[0, j].loglog(np.arange(1, len(gap) + 1), gap, label=m)
            ax[1, j].loglog(np.maximum(o["time"][1:], 1e-6) * 1e3, gap[1:])
        ax[0, j].set_title(name, fontsize=7)
        ax[0, j].set_xlabel("iteration + 1")
        ax[1, j].set_xlabel("time (ms)")
    for a in ax.ravel():
        a.axhline(tol, color="gray", ls=":")
        log_ticks(a.xaxis, *a.get_xlim())
    ax[0, 0].set_ylabel("(f − f*)/f*")
    ax[1, 0].set_ylabel("(f − f*)/f*")
    ax[0, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RES + "/figs/e2_convergence.pdf")
    pd.DataFrame(rows).to_csv(RES + "/e2_convergence.csv", index=False)
    print(pd.DataFrame(rows))


def e3():
    # Stack Loss: delta chosen by leave-one-out; show OLS residuals, Huber weights, LAD residuals
    d = sm.datasets.stackloss.load_pandas().data
    Xi = add1(standardize(d[["AIRFLOW", "WATERTEMP", "ACIDCONC"]].to_numpy(float))[0])
    y = d["STACKLOSS"].to_numpy(float)
    n = len(y)

    def huber_fit(A, b, c):
        sh = mad_sigma(b - A @ irls(A, b, "lad", tol=1e-10)["beta"])
        return irls(A, b, "huber", c * sh, tol=1e-12)

    loo = [np.mean([abs(y[i] - Xi[i] @ huber_fit(Xi[np.arange(n) != i], y[np.arange(n) != i], c)["beta"])
                    for i in range(n)]) for c in DELTA_C]
    c = DELTA_C[np.argmin(loo)]
    lad = irls(Xi, y, "lad", tol=1e-12, max_iter=1000)["beta"]
    sh = mad_sigma(y - Xi @ lad)
    h = irls(Xi, y, "huber", c * sh, tol=1e-12)
    r = y - Xi @ ols(Xi, y)
    tab = pd.DataFrame({"obs": np.arange(1, n + 1), "ols_std_resid": r / np.sqrt(r @ r / (n - 4)),
                        "huber_weight": h["w"], "lad_resid_over_sigma": (y - Xi @ lad) / sh})
    tab.to_csv(RES + "/e3_stackloss_weights.csv", index=False)
    print(tab.round(3))
    colors = ["red" if i in (1, 3, 4, 21) else "gray" for i in tab.obs]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 1.9))
    for a, col, title in zip(ax, tab.columns[1:], ["(a) OLS std. residual", f"(b) Huber weight, δ={c}σ̂",
                                                   "(c) LAD residual / σ̂"]):
        a.bar(tab.obs, tab[col], color=colors)
        a.set_title(title)
        a.set_xlabel("observation")
    fig.tight_layout()
    fig.savefig(RES + "/figs/e3_stackloss.pdf")

    # California Housing: 5 random 60/20/20 splits, lambda and delta chosen by validation MAE
    cal = fetch_california_housing(data_home=DATA_HOME)
    X, y = cal.data, cal.target
    rows = []
    for s in range(5):
        p = np.random.default_rng(s).permutation(len(y))
        tr, va, te = np.split(p, [int(.6 * len(y)), int(.8 * len(y))])
        Xtr, Xva, Xte = [add1(Z) for Z in standardize(X[tr], X[va], X[te])]
        fits, delta, w = fit_all(Xtr, y[tr], lambda b: np.mean(np.abs(y[va] - Xva @ b)), 500, 1e-12)
        inrange = np.abs(Xte[:, 1:]).max(axis=1) <= 10
        for m, b in fits.items():
            r = y[te] - Xte @ b
            rows.append({"seed": s, "method": m, "RMSE": np.sqrt(np.mean(r ** 2)), "MAE": np.mean(np.abs(r)),
                         "MedAE": np.median(np.abs(r)), "RMSE_inrange": np.sqrt(np.mean(r[inrange] ** 2)),
                         "coef_AveOccup": b[1 + cal.feature_names.index("AveOccup")]})
        if s == 0:
            cap = y[tr] >= 5.0
            low = w <= np.quantile(w, 0.05)
            print("delta", delta, "capped share", cap.mean(), "among lowest 5% weights", cap[low].mean(),
                  "mean w capped", w[cap].mean(), "uncapped", w[~cap].mean())
            fig, ax = plt.subplots(figsize=(3.6, 2))
            ax.hist([w[~cap], w[cap]], bins=25, density=True, label=["y < 5", "y = 5 (capped)"])
            ax.set_yscale("log")
            ax.set_xlabel("Huber IRLS weight")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(RES + "/figs/e3_california.pdf")
    df = pd.DataFrame(rows)
    df.to_csv(RES + "/e3_california.csv", index=False)
    print(df.drop(columns="seed").groupby("method").agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    steps = {"verify": verify, "e1": e1, "e2": e2, "e3": e3, "e4": e4}
    for name in sys.argv[1:] or steps:
        steps[name]()
