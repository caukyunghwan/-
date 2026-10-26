
"""
선택된 8개 피처 생성 + 피처 표준화 + 최소제곱 회귀.
NumPy만 사용하며 학습한 파라미터를 model.pkl에 저장.
"""

import os
import pickle
import numpy as np

from submission import _raw_features, _expand, predict


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(here, "..", "data", "train.npz")

    d = np.load(train_path)
    X = d["X"].astype(np.float64)
    y = d["y"].astype(np.float64).reshape(-1)

    # 1. 원본 X에서 선택된 피처 8개 생성
    F = _raw_features(X)  # [N, 8]
    
    #지피티의 일부 평균 수정
    # 2. 확장된 피처의 표준화 통계 (Train 기준)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0

    # 3. 표준화된 피처 + 절편 생성
    Phi = _expand(X, mu, sd)  # [N, 9]
    P = Phi.shape[1]

    lam = 1
    A = Phi.T @ Phi
    reg = lam * np.eye(P)
    reg[0, 0] = 0.0  # 절편 항은 정규화하지 않음
    w = np.linalg.solve(A + reg, Phi.T @ y)

    # 5. 가중치와 Train 표준화 통계 저장
    model = {
        "w": w,
        "mu": mu,
        "sd": sd
    }

    out_path = os.path.join(here, "model.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(model, f)

    print(f"saved {out_path}  P(확장특징수)={P}")

    # 6. 자체 검증 (Train R^2)
    yhat = predict(model, X)

    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot

    print(f"train R^2 = {r2:.4f}")


if __name__ == "__main__":
    main()

