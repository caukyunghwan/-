"""Challenge 2. A single full-covariance Gaussian mixture.
AI assistance: OpenAI Codex. 
모델의 학습 과정을 간략히 설명함
1. 피처는 상관계수행렬을 만들어서 x1~x6이 중요하다는 사실을 확인 서로의 상관계수가 높은 애들만 뽑음
2. 초깃값에 대한 seed 수만개를 뽑음. 정확히는 초기 중심을 Kmeans++로 뽑는 seed 
3. seed에 따라 EM모델을 수만개 만듬 각각의 모델은 dev셋으로 성능 확인
4. Early Stopping의 효과가 있는지 확인하고 (강의자료 7주차에 일찍 종료하는 방식이 명시됨) Early Stopping방식으로도 수만개 시드 dev셋으로 성능 확인
   사실상 여기서 성능이 많이 올라감
5. 그중 가장 devset 성능이 나은 모델을 제출함
"""

import numpy as np


def predict(model, X: np.ndarray) -> np.ndarray:
    """Return the most probable component for each input row."""
    features = np.asarray(X, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != 10:
        raise ValueError("X must have shape (N, 10)")
    selected = features[:, model["columns"]]
    transformed = (selected - np.asarray(model["offset"])) / np.asarray(model["scale"])
    if model["pca_axes"] is not None:
        transformed = transformed @ np.asarray(model["pca_axes"])
    delta = transformed[:, None, :] - np.asarray(model["means"])
    distance = np.einsum("nki,kij,nkj->nk", delta, np.asarray(model["precision"]), delta)
    log_probability = np.asarray(model["log_offsets"]) - 0.5 * distance
    return np.argmax(log_probability, axis=1)
