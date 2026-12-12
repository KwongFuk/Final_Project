import time
import numpy as np


def huber_loss(r, d):
    a = np.abs(r)
    return np.where(a <= d, 0.5 * r * r, d * a - 0.5 * d * d)


def huber_psi(r, d):
    return np.clip(r, -d, d)


def objective(X, y, b, loss, d=None):
    r = y - X @ b
    if loss == "huber":
        return np.mean(huber_loss(r, d))
    return np.mean(np.abs(r))


def weights(r, loss, d=None, eta=1e-6):
    a = np.abs(r)
    if loss == "huber":
        return np.where(a <= d, 1.0, d / np.maximum(a, 1e-300))
    return 1.0 / np.maximum(a, eta)


# IRLS: b = (X^T W X)^-1 X^T W y
def irls(X, y, loss="huber", d=None, eta=1e-6, tol=1e-10, max_iter=500, f_star=None):
    b = np.linalg.solve(X.T @ X, X.T @ y)
    f = objective(X, y, b, loss, d)
    obj = [f]
    times = [0.0]
    t0 = time.perf_counter()
    k = 0
    for k in range(1, max_iter + 1):
        w = weights(y - X @ b, loss, d, eta)
        Xw = X * w[:, None]
        b = np.linalg.solve(Xw.T @ X, Xw.T @ y)
        f_new = objective(X, y, b, loss, d)
        obj.append(f_new)
        times.append(time.perf_counter() - t0)
        if f_star is not None:
            done = (f_new - f_star) / abs(f_star) <= tol
        else:
            done = abs(f - f_new) / max(abs(f), 1e-300) < tol
        f = f_new
        if done:
            break
    w = weights(y - X @ b, loss, d, eta)
    return {"beta": b, "w": w, "obj": np.array(obj), "time": np.array(times), "iters": k}


# gradient descent for huber, step = 1/L
def gd_huber(X, y, d, tol=1e-10, max_iter=100000, f_star=None):
    n = X.shape[0]
    t0 = time.perf_counter()
    L = np.linalg.norm(X, 2) ** 2 / n
    b = np.linalg.solve(X.T @ X, X.T @ y)
    f = objective(X, y, b, "huber", d)
    obj = [f]
    times = [time.perf_counter() - t0]
    k = 0
    for k in range(1, max_iter + 1):
        grad = -(X.T @ huber_psi(y - X @ b, d)) / n
        b = b - grad / L
        f_new = objective(X, y, b, "huber", d)
        obj.append(f_new)
        times.append(time.perf_counter() - t0)
        if f_star is not None:
            done = (f_new - f_star) / abs(f_star) <= tol
        else:
            done = abs(f - f_new) / max(abs(f), 1e-300) < tol
        f = f_new
        if done:
            break
    return {"beta": b, "obj": np.array(obj), "time": np.array(times), "iters": k}
