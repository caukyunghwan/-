"""챌린지 2 제출4 — 제출3(BIC) + dev_far 섞기 안전장치.

model.pkl : {"dims": [6], "weights": [K], "means": [K, d], "covs": [K, d, d],   (train X 로 학습한 source GMM, 제출1·2·3과 같음)
             "pool_X": [600, d]}                                                (dev_far 의 X, d0~d5만. 라벨 없음)
predict   :
  1. 제출3과 똑같이 공분산 가정 3가지(scale·axis·free)로 EM → BIC 최소인 결과 (라벨1).
  2. BIC 가 scale 을 골랐고 퍼짐 배율 평균 c̄ = Σ π_k c_k > FAR_CBAR 이면 (far 배치로 판단):
     test 점 + dev_far 점(가중치 POOL_LAM)을 같이 넣고 scale-EM → 라벨2.
  3. 안전장치: G = 2·N·(ℓ_own − ℓ_pool) ≤ GATE_DELTA 일 때만 라벨2, 아니면 라벨1.
     ℓ_own = 1번 scale 파라미터에서 test 점 평균 로그우도, ℓ_pool = 2번 파라미터에서 test 점 평균 로그우도.
     G 가 크다 = dev_far 를 섞으니 test 점이 잘 안 맞는다 = test 의 shift 가 dev_far 와 다르다 → 섞지 않는다.
  2·3번에서 수치 오류가 나면 라벨1. numpy 만 사용.

[제출3 vs 제출4 차이]
- 1번(_adapt, predict 의 BIC 선택)은 제출3 코드 그대로. 2·3번(_adapt_pool, _gated)이 추가된 부분.
- 섞지 않는 경우(near 배치, BIC 가 axis·free 를 고른 배치, G > GATE_DELTA)에는 예측이 제출3과 같다.
- 근거 (EXPERIMENTS #19, #20):
  * dev_far 반반 cross-fit (섞는 점과 채점하는 점을 나눔): far +0.50 (300개), +0.96 (200개)
  * shift 가 dev_far 와 다른 synthetic 반례: 섞은 비율 0%, 차이 0.00
  * dev_far 와 조금만 다른 shift: 평균 손해 없음
  * 이득은 hidden test_far 가 dev_far 와 같은 shift 일 때만. 다르면 제출3과 같음.
"""

import numpy as np

REG = 1e-4        # 공분산 대각선에 더하는 값
W_FLOOR = 1e-3    # 군집 비율 하한 (군집이 사라지는 것 방지)
MAX_ITER = 200
TOL = 1e-6
COV_PARAMS = {"scale": lambda d: 1, "axis": lambda d: d, "free": lambda d: d * (d + 1) // 2}

FAR_CBAR = 1.2    # 퍼짐 배율 평균이 이보다 크면 far 배치로 판단 (near 는 약 1)
POOL_LAM = 0.5    # 섞는 dev_far 점 하나의 가중치 (test 점은 1)
GATE_DELTA = 14.4 # 안전장치 기준값: 같은 shift 에서 나온 G 의 90번째 백분위수 (EXPERIMENTS #20)


def _log_gauss(X, mean, cov):
    d = X.shape[1]
    L = np.linalg.cholesky(cov)
    sol = np.linalg.solve(L, (X - mean).T)
    maha = np.sum(sol ** 2, axis=0)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (maha + logdet + d * np.log(2 * np.pi))


def _log_joint(Z, w, mu, S):
    return np.stack([np.log(w[k]) + _log_gauss(Z, mu[k], S[k]) for k in range(len(w))], axis=1)


def _lse(J):
    m = J.max(1, keepdims=True)
    return m.squeeze(1) + np.log(np.exp(J - m).sum(1))


def _posterior(Z, w, mu, S):
    J = _log_joint(Z, w, mu, S)
    m = J.max(1, keepdims=True)
    P = np.exp(J - m)
    ll = (m.squeeze(1) + np.log(P.sum(1))).mean()
    return P / P.sum(1, keepdims=True), ll


def _adapt(Z, w0, mu0, S0, cov):
    """제출3과 같은 EM. 반환: (labels, BIC, 최종 (w, mu, S), 평균 로그우도, 퍼짐 배율 평균 c̄)"""
    N, d = Z.shape
    K = len(w0)
    w, mu, S = w0.copy(), mu0.copy(), S0.copy()
    inv0 = np.linalg.inv(S0)
    eig0 = [np.linalg.eigh(S0[k])[1] for k in range(K)]
    c = np.ones(K)
    prev = -np.inf
    for _ in range(MAX_ITER):
        R, ll = _posterior(Z, w, mu, S)          # E-step
        if ll - prev < TOL:
            break
        prev = ll
        Nk = R.sum(0)                            # M-step
        w = np.maximum(Nk / N, W_FLOOR)
        w = w / w.sum()
        mu = (R.T @ Z) / Nk[:, None]
        for k in range(K):
            diff = Z - mu[k]
            Sk = (R[:, k, None] * diff).T @ diff / Nk[k]     # 가중 표본공분산
            if cov == "scale":                                # 크기 c 만
                c[k] = np.trace(inv0[k] @ Sk) / d
                S[k] = c[k] * S0[k]
            elif cov == "axis":                               # train 고유축 방향 고정, 축마다 분산
                V = eig0[k]
                lam = np.einsum("ij,jk,ki->i", V.T, Sk, V)
                S[k] = (V * lam) @ V.T
            else:                                             # 전부
                S[k] = Sk
            S[k] = S[k] + REG * np.eye(d)
    R, ll = _posterior(Z, w, mu, S)
    p = (K - 1) + K * d + K * COV_PARAMS[cov](d)
    bic = -2.0 * ll * N + p * np.log(N)
    return np.argmax(R, axis=1), bic, (w, mu, S), ll, float(w @ c)


def _adapt_pool(Z, P, w0, mu0, S0):
    """★ 제출4에서 추가: test 점(가중치 1) + dev_far 점(가중치 POOL_LAM) 으로 scale-EM. 반환: 최종 (w, mu, S)"""
    A = np.vstack([Z, P])
    v = np.concatenate([np.ones(len(Z)), np.full(len(P), POOL_LAM)])
    d = Z.shape[1]
    K = len(w0)
    w, mu, S = w0.copy(), mu0.copy(), S0.copy()
    inv0 = np.linalg.inv(S0)
    prev = -np.inf
    for _ in range(MAX_ITER):
        J = _log_joint(A, w, mu, S)              # E-step (가중 로그우도로 수렴 판정)
        L = _lse(J)
        ll = float(v @ L) / v.sum()
        if ll - prev < TOL:
            break
        prev = ll
        Rv = np.exp(J - L[:, None]) * v[:, None]  # 책임도 × 점 가중치
        Nk = Rv.sum(0)                           # M-step
        w = np.maximum(Nk / v.sum(), W_FLOOR)
        w = w / w.sum()
        mu = (Rv.T @ A) / Nk[:, None]
        for k in range(K):
            diff = A - mu[k]
            Sk = (Rv[:, k, None] * diff).T @ diff / Nk[k]
            S[k] = (np.trace(inv0[k] @ Sk) / d) * S0[k] + REG * np.eye(d)
    return w, mu, S


def _gated(Z, P, w0, mu0, S0, ll_own, labels):
    """★ 제출4에서 추가: 섞은 결과가 test 점을 충분히 잘 설명할 때(G ≤ GATE_DELTA)만 섞은 라벨을 쓴다."""
    w, mu, S = _adapt_pool(Z, P, w0, mu0, S0)
    J = _log_joint(Z, w, mu, S)
    G = 2.0 * len(Z) * (ll_own - _lse(J).mean())
    if np.isfinite(G) and G <= GATE_DELTA:
        return np.argmax(J, axis=1)
    return labels


def predict(model, X):
    Z = np.asarray(X, dtype=np.float64)[:, model["dims"]]
    w0 = np.asarray(model["weights"], dtype=np.float64)
    mu0 = np.asarray(model["means"], dtype=np.float64)
    S0 = np.asarray(model["covs"], dtype=np.float64)
    best = None
    for cov in ("scale", "axis", "free"):        # 1. 제출3: 같은 BIC 면 앞쪽(단순한 가정)을 유지
        try:
            labels, bic, _, ll, cbar = _adapt(Z, w0, mu0, S0, cov)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            continue
        if np.isfinite(bic) and (best is None or bic < best[0]):
            best = (bic, labels, cov, ll, cbar)
    if best is None:                             # 안전장치: source 그대로
        R, _ = _posterior(Z, w0, mu0, S0)
        return np.argmax(R, axis=1).astype(np.int64)
    _, labels, cov, ll, cbar = best
    if cov == "scale" and cbar > FAR_CBAR and "pool_X" in model:   # 2·3. far 배치 → 안전장치 있는 섞기
        try:
            P = np.asarray(model["pool_X"], dtype=np.float64)
            labels = _gated(Z, P, w0, mu0, S0, ll, labels)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            pass
    return labels.astype(np.int64)
