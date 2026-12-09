"""공지(2026-12-09) 변경점을 '강하게' 흉내 낸 어려운 검증셋 val_hard 를 train 에서만 만든다 (dev 안 씀).

#6 의 스트레스 셋은 변형이 약해서(현재 모델 92~96) 실제 새 dev(62.2)를 설명하지 못했다.
공지에는 변형 크기가 없으므로, 여기서는 일부러 크게 잡는다.
  - 노이즈: 솔트앤페퍼 밀도 0~40% 무작위
  - 기울기·종횡비: 회전 ±25° 추가(원래 ±22° 와 합쳐 최대 약 ±47°), 기울임 ±0.5, 종횡비 e^±0.5
  - 작은 획: 짧은 선분 최대 3개 (각 50%) / 대각선: 50%
  - 잘림: 40% 의 이미지에서 글자 반경의 10~40% 가 프레임 밖으로
  - 그 밖: 크기 e^±0.2, 이동 ±3px, 탄성 1.5px, 굵게 20%·얇게 10%
출발 이미지: tmp/val_split.npz 의 val 990장 (설계 실험의 학습에서 빠진 것), 시드 2024.
한계: 학습 증강과 같은 코드(aug.augment)로 만들기 때문에, 그 증강으로 학습한 모델에게는 유리하다.
실행: py scripts/make_hard.py  ->  tmp/val_hard.npz (X: [990,4096], 1=흰 배경)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import median3
from aug import augment

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
HARD = dict(rot=25, scale=0.2, aspect=0.5, shear=0.5, shift=3, elastic=1.5, p_dilate=0.2, p_erode=0.1,
            noise=0.40, p_crop=0.4, crop_lo=0.1, crop_hi=0.4, p_strokes=0.5, p_diag=0.5)


def main():
    d = np.load(os.path.join(ROOT, "data", "train.npz"))
    sp = np.load(os.path.join(ROOT, "tmp", "val_split.npz"))
    ink = median3(1.0 - d["X"][sp["val"]].reshape(-1, 64, 64).astype(np.float32))
    out = augment(ink, np.random.default_rng(2024), HARD)
    X = (1.0 - out).reshape(len(out), -1).astype(np.float32)
    np.savez_compressed(os.path.join(ROOT, "tmp", "val_hard.npz"), X=X)
    print("val_hard", X.shape)


if __name__ == "__main__":
    main()
