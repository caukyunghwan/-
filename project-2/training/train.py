"""제출물 학습 — source GMM 은 (full, d0~d5, seed 0)으로 train X 에서 학습.

적응(TTA)은 predict 안에서 일어나므로 model.pkl 에는 source 파라미터만 저장한다.
"""

import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gmm_lib import fit_gmm_model  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "submissions", "step5_gmm_tta")
# 저장할 폴더를 인자로 바꿀 수 있음: py -3 scripts/train_step5.py submissions/step7_gmm_tta_scale
if len(sys.argv) > 1:
    OUT_DIR = os.path.abspath(sys.argv[1])


def main():
    X = np.load(os.path.join(HERE, "..", "data", "train.npz"))["X"].astype(np.float64)
    m = fit_gmm_model(X, [0, 1, 2, 3, 4, 5], cov_type="full", seed=0, n_init=5)
    model = {"dims": m["dims"], "weights": m["weights"], "means": m["means"], "covs": m["covs"]}
    with open(os.path.join(OUT_DIR, "model.pkl"), "wb") as f:
        pickle.dump(model, f)
    print(f"저장: {os.path.abspath(OUT_DIR)}  (train 평균 로그우도 {m['train_ll']:.4f})")


if __name__ == "__main__":
    main()
