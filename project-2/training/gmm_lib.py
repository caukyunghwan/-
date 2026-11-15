"""4단계 공용 코드 — 가우시안 혼합(GMM) + EM (NumPy만).

model 키
- dims     : 사용할 차원
- weights  : [K] 군집 비율 π_k
- means    : [K, d] 군집 평균 μ_k
- covs     : [K, d, d] 군집 공분산 Σ_k  (diag 모델도 대각행렬로 저장)
- cov_type : "full" | "diag"
- reg      : 공분산 대각선에 더하는 작은 값 (특이행렬 방지)

predict_gmm(model, X): 각 표본의 사후확률 p(k | x) 가 가장 큰 군집.
"""

import numpy as np

from kmeans_lib import kmeans_pp_init, sq_dist


# ---------------------------------------------------------------- 확률 계산
def log_gauss(X, mean, cov):
    """log N(x | mean, cov), 모든 표본에 대해 [N]. 촐레스키 분해 사용(역행렬 직접 계산보다 안정)."""
    d = X.shape[1]
    L = np.linalg.cholesky(cov)                      # cov = L L^T
    sol = np.linalg.solve(L, (X - mean).T)           # L^{-1}(x - μ)
    maha = np.sum(sol ** 2, axis=0)                  # 마할라노비스 거리²
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (maha + logdet + d * np.log(2 * np.pi))


def logsumexp(A, axis=1):
    m = A.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(A - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def log_joint(X, weights, means, covs):
    """[N, K] : log π_k + log N(x | μ_k, Σ_k)"""
    return np.stack([np.log(weights[k]) + log_gauss(X, means[k], covs[k])
                     for k in range(len(weights))], axis=1)


# ---------------------------------------------------------------- EM
def m_step(X, R, cov_type, reg):
    """R: [N, K] 책임도(각 표본이 각 군집에 속할 확률). 가중 평균·공분산으로 파라미터 갱신."""
    N, d = X.shape
    Nk = R.sum(0) + 1e-10
    weights = Nk / N
    means = (R.T @ X) / Nk[:, None]
    covs = np.empty((R.shape[1], d, d))
    for k in range(R.shape[1]):
        diff = X - means[k]
        if cov_type == "full":
            covs[k] = (R[:, k, None] * diff).T @ diff / Nk[k]
        else:
            covs[k] = np.diag((R[:, k, None] * diff ** 2).sum(0) / Nk[k])
        covs[k] += reg * np.eye(d)
    return weights, means, covs


def em(X, weights, means, covs, cov_type="full", reg=1e-4, max_iter=500, tol=1e-6):
    """주어진 초기값에서 EM 반복. 반환: (weights, means, covs, 평균 로그우도, 반복 횟수)"""
    prev = -np.inf
    for it in range(1, max_iter + 1):
        J = log_joint(X, weights, means, covs)
        ll_each = logsumexp(J)
        R = np.exp(J - ll_each[:, None])             # E 단계: 책임도
        ll = ll_each.mean()
        weights, means, covs = m_step(X, R, cov_type, reg)   # M 단계
        if ll - prev < tol:
            break
        prev = ll
    return weights, means, covs, ll, it


def init_from_kmeans(X, k, rng, cov_type, reg):
    """k-means++ 로 중심을 뽑고 Lloyd 몇 번 → 하드 배정으로 초기 파라미터."""
    C = kmeans_pp_init(X, k, rng)
    for _ in range(20):
        lab = np.argmin(sq_dist(X, C), axis=1)
        C = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
    lab = np.argmin(sq_dist(X, C), axis=1)
    R = np.eye(k)[lab]
    return m_step(X, R, cov_type, reg)


def fit_gmm(X, k=5, cov_type="full", n_init=5, seed=0, reg=1e-4):
    """n_init 번 다른 초기값으로 EM → 로그우도(라벨 없이 계산 가능) 최대인 해."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        w, m, c = init_from_kmeans(X, k, rng, cov_type, reg)
        w, m, c, ll, it = em(X, w, m, c, cov_type, reg)
        if best is None or ll > best[3]:
            best = (w, m, c, ll, it)
    return best


def fit_gmm_model(Xtrain, dims, cov_type="full", seed=0, n_init=5, reg=1e-4, k=5):
    X = np.asarray(Xtrain, dtype=np.float64)[:, dims]
    w, m, c, ll, it = fit_gmm(X, k, cov_type, n_init, seed, reg)
    return {"dims": list(dims), "weights": w, "means": m, "covs": c,
            "cov_type": cov_type, "reg": reg, "train_ll": ll}


def predict_gmm(model, X):
    Z = np.asarray(X, dtype=np.float64)[:, model["dims"]]
    J = log_joint(Z, model["weights"], model["means"], model["covs"])
    return np.argmax(J, axis=1).astype(np.int64)


def params_from_labels(X, y, k=5, reg=1e-4):
    """[진단용] 정답 라벨로 직접 구한 파라미터 (비지도 학습이 아님 — 상한 확인용)."""
    R = np.eye(k)[y]
    return m_step(np.asarray(X, dtype=np.float64), R, "full", reg)
