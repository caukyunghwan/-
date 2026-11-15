"""3단계 공용 코드 — 전처리 + K-means (NumPy만).

predict_kmeans(model, X) 는 그대로 submission.py 에 들어갈 수 있게 numpy 만 쓴다.

model 키
- dims   : 사용할 차원 인덱스 리스트
- scale  : None | "train" | "test"
           "train" = train 에서 구한 평균·표준편차로 표준화
           "test"  = predict 에 들어온 X 자체의 평균·표준편차로 표준화
- whiten : True 면 train 공분산으로 PCA 화이트닝 (scale 대신)
- mean, std, W : 전처리 파라미터
- centers : 변환된 공간의 군집 중심 [K, d]
"""

import numpy as np


# ---------------------------------------------------------------- 전처리
def select_dims_by_corr(X, thresh=0.2):
    """라벨 없이 고르기: 다른 차원과 |상관| 최대값이 thresh 이상인 차원만 남긴다."""
    C = np.corrcoef(X, rowvar=False)
    np.fill_diagonal(C, 0)
    return [int(j) for j in np.where(np.abs(C).max(0) >= thresh)[0]]


def fit_transform_params(X, dims, scale=None, whiten=False):
    Xs = X[:, dims]
    p = {"dims": list(dims), "scale": scale, "whiten": whiten,
         "mean": Xs.mean(0), "std": Xs.std(0), "W": None}
    if whiten:
        cov = np.cov(Xs, rowvar=False)
        vals, vecs = np.linalg.eigh(cov)
        p["W"] = vecs / np.sqrt(vals)          # Z = (X - mean) @ W → 공분산 = I
    return p


def transform(p, X):
    X = np.asarray(X, dtype=np.float64)[:, p["dims"]]
    if p["whiten"]:
        return (X - p["mean"]) @ p["W"]
    if p["scale"] == "train":
        return (X - p["mean"]) / p["std"]
    if p["scale"] == "test":
        return (X - X.mean(0)) / X.std(0)
    return X


# ---------------------------------------------------------------- K-means
def sq_dist(X, C):
    return np.sum(X ** 2, 1)[:, None] - 2.0 * X @ C.T + np.sum(C ** 2, 1)[None, :]


def kmeans_pp_init(X, k, rng):
    centers = [X[rng.integers(X.shape[0])]]
    for _ in range(k - 1):
        d2 = np.min(sq_dist(X, np.array(centers)), axis=1).clip(0)
        centers.append(X[rng.choice(X.shape[0], p=d2 / d2.sum())])
    return np.array(centers)


def kmeans(X, k=5, n_init=10, n_iter=300, seed=0):
    """k-means++ 초기화 + Lloyd 반복, n_init 번 재시작 중 관성(inertia) 최소."""
    rng = np.random.default_rng(seed)
    best, best_inertia = None, np.inf
    for _ in range(n_init):
        C = kmeans_pp_init(X, k, rng)
        for _ in range(n_iter):
            lab = np.argmin(sq_dist(X, C), axis=1)
            newC = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        inertia = np.min(sq_dist(X, C), axis=1).clip(0).sum()
        if inertia < best_inertia:
            best, best_inertia = C, inertia
    return best


def fit_kmeans_model(Xtrain, dims, scale=None, whiten=False, seed=0, k=5):
    p = fit_transform_params(Xtrain, dims, scale, whiten)
    p["centers"] = kmeans(transform(p, Xtrain), k=k, seed=seed)
    return p


def predict_kmeans(model, X):
    Z = transform(model, X)
    return np.argmin(sq_dist(Z, model["centers"]), axis=1).astype(np.int64)
