"""
챌린지 1 · 지도학습(회귀) 예시 제출(베이스라인).

- numpy만 사용.
- 모델: 특징확장(원본 + 제곱 + 페어와이즈 곱) 후 정규방정식 릿지 회귀.
- 학습은 train_baseline.py 에서 수행하고 파라미터를 model.pkl 로 저장.
- 채점 서버는 이 파일의 predict(model, X) 만 호출한다.

model(dict) 구조:
  {
    "w":    [P] 회귀 계수(절편 포함, 확장특징 기준),
    "mu":   [D] 학습 특징 평균(표준화용),
    "sd":   [D] 학습 특징 표준편차(표준화용),
  }
"""


import numpy as np


def _raw_features(X):
    """원본 X에서 선택된 8개 피처 생성 (아직 표준화하지 않음)."""
    #피처 선택과정에서 전진학습이라는 지피티가 알려준 방식을 활용함.
    X = np.asarray(X, dtype=np.float64)

    x1 = X[:, 0]
    x2 = X[:, 1]
    x3 = X[:, 2]
    x4 = X[:, 3]
    x6 = X[:, 5]
    x8 = X[:, 7]

    feats = [
        np.sin(1.3*x1),
        x6,
        x1 * x4,
        np.sin(1.1*x2)*np.cos(0.8*x3),
        np.sin(0.4*x2 + 0.9*x4)
    ]

    return np.column_stack(feats)


def _expand(X, mu, sd):
    """피처 생성 -> 표준화 -> 절편 추가."""
    F = _raw_features(X)  # [N, 8]

    # Train에서 계산한 피처별 평균과 표준편차 사용
    Fs = (F - mu) / sd

    n = F.shape[0]

    # 절편 + 표준화된 8개 피처
    return np.column_stack([
        np.ones(n),
        Fs
    ])

#아래 프리딕트 함수는 지피티가 확장된 피처와 평균을 같이 맞춰야 한다며 추가로 코드를 수정해줌.
def predict(model, X):
    """model 파라미터로 X([N,D])에 대한 예측값 [N] 반환."""
    X = np.asarray(X, dtype=np.float64)

    
    mu = model["mu"]
    sd = model["sd"]
    w = model["w"]

    Phi = _expand(X, mu, sd)
    yhat = Phi @ w

    return yhat.astype(np.float32).reshape(-1)

