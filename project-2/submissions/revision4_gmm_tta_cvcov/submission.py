"""챌린지 2 제출5 — full GMM (d0~d5) + test-time adaptation, 공분산 가정을 배치 안 5-fold 교차검증으로 선택.

model.pkl : {"dims": [6], "weights": [K], "means": [K, d], "covs": [K, d, d]}  (train X 로 학습한 source GMM, 제출1·2·3과 같음)
predict   :
  1. 들어온 X 를 5조각으로 나눠, 4조각으로 공분산 가정 4가지 각각의 EM 을 source 에서 출발해 돌리고
     나머지 1조각의 평균 로그우도(혼합 밀도)를 잰다. 5번 반복해 모든 점의 held-out 로그우도 평균이 가장 큰 가정을 고른다.
  2. 고른 가정으로 X 전체에 EM 을 다시 돌려 군집 확률 최대인 군집을 반환.
  수치 오류가 나면 그 가정은 후보에서 빠지고, 모두 실패하면 source 로 예측. numpy 만 사용.

공분산 가정 (M-step 에서 Σ_k 갱신 규칙, π_k·μ_k 는 모두 자유롭게 재추정)
  "scale" : Σ_k = c_k Σ0_k                     모양 = train, 크기만     ← 제출2
  "axis"  : Σ_k = V0_k diag(λ_k) V0_kᵀ         축 방향 = train, 축마다 크기
  "a0.5"  : Σ_k = 0.5·c_k Σ0_k + 0.5·S_k        scale 과 free 의 중간 (★ 제출5에서 추가)
  "free"  : Σ_k = S_k                           전부                     ← 제출1

[제출3 vs 제출5 차이]
- model.pkl 은 같다. 다른 건 "가정을 고르는 기준"과 후보에 a0.5 가 추가된 것.
- 제출3: BIC (−2·로그우도 + 파라미터 수·log N). 파라미터 수 벌점이 커서 거의 항상 scale.
- 제출5: 교차검증 로그우도. 실제로 안 본 점을 잘 설명하는 가정을 고름 → 군집 모양이 바뀐 배치에서는 a0.5 를 고름.
- 근거 (EXPERIMENTS #27, #28, far 600개, 제출3 대비):
  * 크기만 바뀐 shift (명세대로): scale 98% 선택, +0.03, 손해 확률 0.00
  * 모양까지 바뀐 shift: a0.5 100% 선택, +0.75 ~ +1.40
  * 크게 다른 shift (synthetic): −0.03, near: 0.00
"""

import numpy as np

REG = 1e-4        # 공분산 대각선에 더하는 값
W_FLOOR = 1e-3    # 군집 비율 하한 (군집이 사라지는 것 방지)
MAX_ITER = 200
TOL = 1e-6
COVS = ("scale", "axis", "a0.5", "free")   # 단순한 순서. 같은 점수면 앞쪽
N_FOLDS = 5
SEED = 0          # 조각 나누기 시드 (같은 입력이면 같은 결과)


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


def _fit(Z, w0, mu0, S0, cov):
    """source 에서 출발한 EM. 반환: 최종 (w, mu, S)"""
    N, d = Z.shape
    K = len(w0)
    w, mu, S = w0.copy(), mu0.copy(), S0.copy()
    inv0 = np.linalg.inv(S0)
    eig0 = [np.linalg.eigh(S0[k])[1] for k in range(K)]
    prev = -np.inf
    for _ in range(MAX_ITER):
        J = _log_joint(Z, w, mu, S)              # E-step
        L = _lse(J)
        ll = L.mean()
        if ll - prev < TOL:
            break
        prev = ll
        R = np.exp(J - L[:, None])
        Nk = R.sum(0)                            # M-step
        w = np.maximum(Nk / N, W_FLOOR)
        w = w / w.sum()
        mu = (R.T @ Z) / Nk[:, None]
        for k in range(K):
            diff = Z - mu[k]
            Sk = (R[:, k, None] * diff).T @ diff / Nk[k]     # 가중 표본공분산
            sc = (np.trace(inv0[k] @ Sk) / d) * S0[k]       # 모양 = train, 크기만
            if cov == "scale":
                S[k] = sc
            elif cov == "axis":
                V = eig0[k]
                S[k] = (V * np.einsum("ij,jk,ki->i", V.T, Sk, V)) @ V.T
            elif cov == "a0.5":                              # ★ 제출5에서 추가: scale 과 free 반반
                S[k] = 0.5 * sc + 0.5 * Sk
            else:
                S[k] = Sk
            S[k] = S[k] + REG * np.eye(d)
    return w, mu, S


def _choose_cov(Z, w0, mu0, S0):
    """★ 제출5에서 추가: 5-fold 교차검증 held-out 평균 로그우도가 가장 큰 가정."""
    N = len(Z)
    folds = np.array_split(np.random.default_rng(SEED).permutation(N), N_FOLDS)
    held = {c: [] for c in COVS}
    for f in folds:
        tr = np.setdiff1d(np.arange(N), f)
        for c in COVS:
            try:
                held[c].append(_lse(_log_joint(Z[f], *_fit(Z[tr], w0, mu0, S0, c))))
            except (np.linalg.LinAlgError, FloatingPointError, ValueError):
                held[c].append(np.full(len(f), -np.inf))
    score = {c: np.concatenate(held[c]).mean() for c in COVS}
    best = None
    for c in COVS:
        if np.isfinite(score[c]) and (best is None or score[c] > score[best]):
            best = c
    return best


def predict(model, X):
    Z = np.asarray(X, dtype=np.float64)[:, model["dims"]]
    w0 = np.asarray(model["weights"], dtype=np.float64)
    mu0 = np.asarray(model["means"], dtype=np.float64)
    S0 = np.asarray(model["covs"], dtype=np.float64)
    order = list(COVS)
    try:
        if len(Z) >= 10 * N_FOLDS:               # 너무 작은 배치는 조각이 작아 교차검증 생략 → scale 부터
            best = _choose_cov(Z, w0, mu0, S0)
            if best is not None:
                order = [best] + [c for c in COVS if c != best]
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        pass
    for cov in order:                            # 고른 가정, 실패하면 다음 가정
        try:
            J = _log_joint(Z, *_fit(Z, w0, mu0, S0, cov))
            if np.all(np.isfinite(J)):
                return np.argmax(J, axis=1).astype(np.int64)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            continue
    J = _log_joint(Z, w0, mu0, S0)               # 안전장치: source 그대로
    return np.argmax(J, axis=1).astype(np.int64)
