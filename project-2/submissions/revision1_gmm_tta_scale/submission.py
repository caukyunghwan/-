"""챌린지 2 제출2 — full GMM (d0~d5) + test-time adaptation, 공분산 모양 고정(scale).

model.pkl : {"dims": [6], "weights": [K], "means": [K, d], "covs": [K, d, d]}  (train X 로 학습한 source GMM)
predict   : source 파라미터에서 출발해, 들어온 X 만으로(라벨 없이) EM 을 수렴할 때까지 다시 돌린다.
            - 비율 π_k, 평균 μ_k : 자유롭게 재추정
            - 공분산 Σ_k = c_k · Σ0_k : 모양(Σ0_k)은 train 그대로, 크기 c_k 만 재추정
              c_k = tr(Σ0_k⁻¹ S_k) / d  (S_k = 가중 표본공분산, 모양 고정일 때 c_k 의 MLE)
            수치 오류가 나면 source 파라미터로 예측. numpy 만 사용.

[제출1 vs 제출2 차이]
- model.pkl 은 두 제출이 완전히 같다 (같은 source GMM).
- 다른 곳은 _adapt_scale 의 M-step 에서 군집 공분산 Σ_k 를 갱신하는 부분뿐이다.
  * 제출1          : Σ_k 를 test 배치로 통째로 재추정 → 군집마다 6x6 대칭행렬의 21개 값 전부 (5개 군집 = 105개)
  * 제출2(이 파일) : Σ_k = c_k · Σ0_k → train 공분산의 모양은 그대로, 크기 c_k 1개만 재추정 (5개 군집 = 5개)
- 비율 π_k 와 평균 μ_k 는 두 제출 모두 똑같이 자유롭게 재추정한다.
- 왜: 군집당 73~245개로 21개 값을 추정하면 추정 잡음(분산)이 크다. 원문의 "공분산 확대"와
  dev_far 공분산 모양 검정(5개 군집 모두 p 0.086~0.888)이 "크기만 바뀜"을 지지 → 추정할 값을 1개로 줄임.
- 대가: test_far 가 공분산 모양까지 바꾸면 손해 (synthetic 모양 변화 shift 에서 −4.0, EXPERIMENTS #7).
- 로컬 dev 점수: 제출1 near 93.9 / far 81.4, 제출2 near 93.8 / far 84.9 (EXPERIMENTS #5, #7)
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


def _adapt_scale(Z, w, mu, S0):
    N, d = Z.shape
    K = len(w)
    w, mu, S = w.copy(), mu.copy(), S0.copy()
    inv0 = np.linalg.inv(S0)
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
            # ★ 제출1 vs 제출2 차이가 나는 유일한 곳
            # 제출1은 아래 Sk 를 그대로 새 Σ_k 로 썼다 (21개 값 전부 재추정).
            # 제출2는 Sk 에서 크기 c 하나만 뽑고, 모양은 train 의 Σ0_k 를 그대로 쓴다.
            Sk = (R[:, k, None] * diff).T @ diff / Nk[k]   # 가중 표본공분산 (제출1과 같음)
            c = np.trace(inv0[k] @ Sk) / d       # 크기만 추정: 모양 고정일 때 c 의 최대우도 추정
            S[k] = c * S0[k] + REG * np.eye(d)   # 모양 = train, 크기 = c
    R, _ = _posterior(Z, w, mu, S)
    return np.argmax(R, axis=1)


def predict(model, X):
    Z = np.asarray(X, dtype=np.float64)[:, model["dims"]]
    w0 = np.asarray(model["weights"], dtype=np.float64)
    mu0 = np.asarray(model["means"], dtype=np.float64)
    S0 = np.asarray(model["covs"], dtype=np.float64)
    try:
        labels = _adapt_scale(Z, w0, mu0, S0)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        R, _ = _posterior(Z, w0, mu0, S0)        # 안전장치: source 그대로
        labels = np.argmax(R, axis=1)
    return labels.astype(np.int64)
