"""챌린지 2 제출1 — full GMM (d0~d5) + test-time adaptation (ML-EM, 공분산 자유).

model.pkl : {"dims": [6], "weights": [K], "means": [K, d], "covs": [K, d, d]}  (train X 로 학습한 source GMM)
predict   : source 파라미터에서 출발해, 들어온 X 만으로(라벨 없이) EM 을 수렴할 때까지 다시 돌린 뒤
            사후확률이 가장 큰 군집을 반환. 수치 오류가 나면 source 파라미터로 예측. numpy 만 사용.

"""

import numpy as np

REG = 1e-4        # 공분산 대각선에 더하는 값
W_FLOOR = 1e-3    # 군집 비율 하한 (군집이 사라지는 것 방지)
MAX_ITER = 200
TOL = 1e-6


def _log_gauss(X, mean, cov):
    d = X.shape[1]
    L = np.linalg.cholesky(cov)
    sol = np.linalg.solve(L, (X - mean).T)
    maha = np.sum(sol ** 2, axis=0)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (maha + logdet + d * np.log(2 * np.pi))


def _posterior(Z, w, mu, S):
    J = np.stack([np.log(w[k]) + _log_gauss(Z, mu[k], S[k]) for k in range(len(w))], axis=1)
    m = J.max(1, keepdims=True)
    P = np.exp(J - m)
    ll = (m.squeeze(1) + np.log(P.sum(1))).mean()
    return P / P.sum(1, keepdims=True), ll


def _adapt(Z, w, mu, S):
    N, d = Z.shape
    K = len(w)
    w, mu, S = w.copy(), mu.copy(), S.copy()
    prev = -np.inf
    for _ in range(MAX_ITER):
        R, ll = _posterior(Z, w, mu, S)          # E-step
        if ll - prev < TOL:
            break
        prev = ll
        Nk = R.sum(0)                            # M-step (ML)
        w = np.maximum(Nk / N, W_FLOOR)
        w = w / w.sum()
        mu = (R.T @ Z) / Nk[:, None]
        for k in range(K):
            diff = Z - mu[k]
            # ★ 제출1 vs 제출2 차이가 나는 유일한 곳
            # 제출1: 가중 표본공분산을 그대로 새 Σ_k 로 → 21개 값 전부 test 배치에 맞춤
            # (제출2는 여기서 c = tr(Σ0_k⁻¹ S_k) / d 를 구해 Σ_k = c · Σ0_k 로 둔다)
            S[k] = (R[:, k, None] * diff).T @ diff / Nk[k] + REG * np.eye(d)
    R, _ = _posterior(Z, w, mu, S)
    return np.argmax(R, axis=1)


def predict(model, X):
    Z = np.asarray(X, dtype=np.float64)[:, model["dims"]]
    w0 = np.asarray(model["weights"], dtype=np.float64)
    mu0 = np.asarray(model["means"], dtype=np.float64)
    S0 = np.asarray(model["covs"], dtype=np.float64)
    try:
        labels = _adapt(Z, w0, mu0, S0)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        R, _ = _posterior(Z, w0, mu0, S0)        # 안전장치: source 그대로
        labels = np.argmax(R, axis=1)
    return labels.astype(np.int64)
