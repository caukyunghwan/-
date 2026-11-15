"""챌린지 2 제출3 — full GMM (d0~d5) + test-time adaptation, 배치마다 공분산 가정을 BIC 로 선택.

model.pkl : {"dims": [6], "weights": [K], "means": [K, d], "covs": [K, d, d]}  (train X 로 학습한 source GMM)
predict   : source 파라미터에서 출발해, 들어온 X 만으로(라벨 없이) 공분산 가정 3가지로 각각 EM 을 수렴까지 돌리고
            BIC 가 가장 작은 결과를 고른다. 수치 오류가 난 가정은 후보에서 빠지고, 모두 실패하면 source 로 예측.
            numpy 만 사용.

공분산 가정 (M-step 에서 군집 공분산 Σ_k 를 갱신하는 규칙)
  "scale" : Σ_k = c_k · Σ0_k              모양 = train 그대로, 크기 c_k 만 재추정      (군집당 1개)   ← 제출2
  "axis"  : Σ_k = V0_k diag(λ_k) V0_kᵀ   축 방향 = train 그대로, 축마다 크기 재추정    (군집당 6개)
  "free"  : Σ_k = S_k                     전부 재추정                                  (군집당 21개)  ← 제출1
  π_k, μ_k 는 세 가정 모두 자유롭게 재추정.
BIC = −2 · 총 로그우도 + p · log N,  p = (K−1) + K·d + K·(공분산 파라미터 수). 작을수록 좋음.

[제출1 · 제출2 · 제출3 차이]
- model.pkl 은 세 제출이 완전히 같다 (같은 source GMM). 다른 건 submission.py 의 공분산 갱신 규칙뿐.
- 제출1 = 항상 free, 제출2 = 항상 scale, 제출3(이 파일) = 배치마다 BIC 로 셋 중 하나.
- 로컬 dev: 제출3은 dev_near·dev_far 모두 scale 을 골라 예측이 제출2와 같다 (near 93.8 / far 84.9).
- synthetic 6종 × N 600/200 (EXPERIMENTS #11): 평균 90.0, 최대 regret 1.19 (제출2 89.4 / 3.27, 제출1 85.3 / 19.88).
  제출2 대비 조건별 차이 −0.4 ~ +2.9.
"""

import numpy as np

REG = 1e-4        # 공분산 대각선에 더하는 값
W_FLOOR = 1e-3    # 군집 비율 하한 (군집이 사라지는 것 방지)
MAX_ITER = 200
TOL = 1e-6
COV_PARAMS = {"scale": lambda d: 1, "axis": lambda d: d, "free": lambda d: d * (d + 1) // 2}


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


def _adapt(Z, w0, mu0, S0, cov):
    """source 에서 출발한 EM. 반환: (labels, BIC)"""
    N, d = Z.shape
    K = len(w0)
    w, mu, S = w0.copy(), mu0.copy(), S0.copy()
    inv0 = np.linalg.inv(S0)
    eig0 = [np.linalg.eigh(S0[k])[1] for k in range(K)]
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
            # ★ 제출1·2·3 차이가 나는 곳: 공분산 가정별 갱신 규칙
            if cov == "scale":                                # 제출2와 같음: 크기 c 만
                S[k] = (np.trace(inv0[k] @ Sk) / d) * S0[k]
            elif cov == "axis":                               # train 고유축 방향 고정, 축마다 분산
                V = eig0[k]
                lam = np.einsum("ij,jk,ki->i", V.T, Sk, V)
                S[k] = (V * lam) @ V.T
            else:                                             # 제출1과 같음: 전부
                S[k] = Sk
            S[k] = S[k] + REG * np.eye(d)
    R, ll = _posterior(Z, w, mu, S)
    p = (K - 1) + K * d + K * COV_PARAMS[cov](d)
    bic = -2.0 * ll * N + p * np.log(N)
    return np.argmax(R, axis=1), bic


def predict(model, X):
    Z = np.asarray(X, dtype=np.float64)[:, model["dims"]]
    w0 = np.asarray(model["weights"], dtype=np.float64)
    mu0 = np.asarray(model["means"], dtype=np.float64)
    S0 = np.asarray(model["covs"], dtype=np.float64)
    best = None
    for cov in ("scale", "axis", "free"):        # 같은 BIC 면 앞쪽(단순한 가정)을 유지
        try:
            labels, bic = _adapt(Z, w0, mu0, S0, cov)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            continue
        if np.isfinite(bic) and (best is None or bic < best[0]):
            best = (bic, labels)
    if best is None:                             # 안전장치: source 그대로
        R, _ = _posterior(Z, w0, mu0, S0)
        return np.argmax(R, axis=1).astype(np.int64)
    return best[1].astype(np.int64)
