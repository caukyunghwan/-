"""CNN 학습 스크립트. 실행: py scripts/train.py 이름 [key=value ...]
결과: tmp/runs/이름/{log.txt, model.pkl}

dev 데이터는 학습에도 설계 판단에도 쓰지 않는다.
- holdout=1 (설계용): train 90%로 학습, tmp/val_split.npz 의 val_near / val_far_syn 으로 평가.
- holdout=0 (최종): train 전체로 학습, 평가 없음.

한 에폭의 흐름
  1) 증강: train 이미지 전체를 새로 변형하고 전처리 (aug.augment_and_prep)
  2) 섞어서 128장씩 배치로 나눔
  3) 배치마다: 128장을 16장씩 8개로 나눠 스레드 8개가 동시에 순전파·역전파
              → 기울기 합치기 → AdamW 로 가중치 갱신 → BN 이동평균 갱신
  4) 에폭이 끝나면 검증셋 정확도·NLL 을 로그에 남김 (holdout=1 일 때)
  (ema>0 이면 3) 뒤에 가중치 이동평균도 갱신하고, 검증·저장은 평균 가중치로 한다)

v5 제출 모델 (e34, 2026-12-11) 재현 명령 — 4배 모델 + 굵은 선·덩어리·두 번 굵게 증강 + EMA, 100에폭:
  python3.14t scripts/train.py e34_c3x4_blocks_thick_ema_full_ep100 arch=c3x4 epochs=100 holdout=0 ema=0.999     aug_rot=50 aug_shear=0.6 aug_aspect=0.6 aug_noise=0.45 aug_p_crop=0.15 aug_p_erase=0.15 aug_p_diag=0.15     aug_p_strokes=0.2 aug_p_curves=0.2 aug_p_persp=0.3 aug_p_blurthr=0.25 aug_p_gauss=0.15 prep_robust=1 prep_med=2     aug_p_lines=0.4 aug_lines_k=4 aug_lines_wlo=2 aug_lines_whi=7 aug_p_clump=0.3 aug_clump_smax=5     aug_p_dilate=0.35 aug_p_dilate2=0.4
  (Intel i5-1340P CPU, free-threaded Python 3.14, 에폭당 약 5~7분, 100에폭 약 11.5시간)

v7 제출 모델 (e36, 2026-12-13) 재현 명령 — v5 설정 + 해상도 40 (R 8.1) + 기울임 펴기·종횡비 정규화 0.5, 150에폭:
  python3.14t scripts/train.py e36_c3x4_ema_s40_aspect_full_ep150 arch=c3x4 epochs=150 holdout=0 ema=0.999 S=40 R=8.1 prep_slant=1 prep_aspect=0.5     aug_rot=50 aug_shear=0.6 aug_aspect=0.6 aug_noise=0.45 aug_p_crop=0.15 aug_p_erase=0.15 aug_p_diag=0.15     aug_p_strokes=0.2 aug_p_curves=0.2 aug_p_persp=0.3 aug_p_blurthr=0.25 aug_p_gauss=0.15 prep_robust=1 prep_med=2     aug_p_lines=0.4 aug_lines_k=4 aug_lines_wlo=2 aug_lines_whi=7 aug_p_clump=0.3 aug_clump_smax=5     aug_p_dilate=0.35 aug_p_dilate2=0.4
  제출 파일은 가중치를 float16 으로 저장 (31.5MB → 15.7MB, 예측은 float32 와 같음): py scripts/build_submission.py e36_c3x4_ema_s40_aspect_full_ep150 notta fp16 v7
  (같은 PC, 전원 연결 때 에폭당 약 7.5~9분 → 150에폭 약 20시간, 배터리로는 에폭당 약 18분. ckpt=1 이라 끊겨도 같은 명령으로 이어짐)
  참고: EMA 계수는 min(0.999, (1+스텝)/(10+스텝)) 이라 0.999 는 약 9,000스텝(이 설정에서 116에폭)부터 쓰인다.

v8 제출 모델 (e38, 2026-12-17) 재현 명령 — v7 설정에서 모델만 깊게 (c3x4deep: 블록마다 합성곱 3개) + 200에폭:
  python3.14t scripts/train.py e38_c3x4deep_ema_s40_aspect_full_ep200 arch=c3x4deep epochs=200 holdout=0 ema=0.999 S=40 R=8.1 prep_slant=1 prep_aspect=0.5     aug_rot=50 aug_shear=0.6 aug_aspect=0.6 aug_noise=0.45 aug_p_crop=0.15 aug_p_erase=0.15 aug_p_diag=0.15     aug_p_strokes=0.2 aug_p_curves=0.2 aug_p_persp=0.3 aug_p_blurthr=0.25 aug_p_gauss=0.15 prep_robust=1 prep_med=2     aug_p_lines=0.4 aug_lines_k=4 aug_lines_wlo=2 aug_lines_whi=7 aug_p_clump=0.3 aug_clump_smax=5     aug_p_dilate=0.35 aug_p_dilate2=0.4 seed=0
  제출 파일 (float16, 43.9MB → 20.9MB): py scripts/build_submission.py e38_c3x4deep_ema_s40_aspect_full_ep200 notta fp16 v8
  (같은 PC, 에폭당 약 15~21분 → 200에폭 약 60시간 (12/14 21:24 ~ 12/17 09:56), 중간에 최대 절전 한 번 있었으나 프로세스가 살아 그대로 이어짐)

v9 후보 모델 (e38_re, 2026-12-18) 재현 명령 — v8(e38) 가중치에서 이어서 50에폭 더 (학습률 다시 올려 0.0005 부터 코사인으로 내림, 시드 1). 나머지 설정은 v8 과 같음:
  python3.14t scripts/train.py e38re_c3x4deep_ema_s40_aspect_full_re50_lr5e4 arch=c3x4deep epochs=50 holdout=0 ema=0.999 S=40 R=8.1 prep_slant=1 prep_aspect=0.5     aug_rot=50 aug_shear=0.6 aug_aspect=0.6 aug_noise=0.45 aug_p_crop=0.15 aug_p_erase=0.15 aug_p_diag=0.15     aug_p_strokes=0.2 aug_p_curves=0.2 aug_p_persp=0.3 aug_p_blurthr=0.25 aug_p_gauss=0.15 prep_robust=1 prep_med=2     aug_p_lines=0.4 aug_lines_k=4 aug_lines_wlo=2 aug_lines_whi=7 aug_p_clump=0.3 aug_clump_smax=5     aug_p_dilate=0.35 aug_p_dilate2=0.4 seed=1 lr=0.0005 init=tmp/runs/e38_c3x4deep_ema_s40_aspect_full_ep200/model.pkl
  제출 파일 (float16, 20.9MB): py scripts/build_submission.py e38re_c3x4deep_ema_s40_aspect_full_re50_lr5e4 notta fp16 v9
  (같은 PC, 에폭당 약 16~40분 (전원 설정에 따라) → 50에폭, 12/17 09:56 ~ 12/18 04:37. 중간에 세 번 끊겼고 에폭마다 저장한 ckpt 에서 같은 명령으로 이어 학습함)
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # 스레드 데이터 병렬을 쓰므로 BLAS 는 1개
import numpy as np, pickle, sys, time, json
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import preprocess, median3
from aug import augment_and_prep
from nn import init_params, forward, backward, softmax_ce, AdamW, update_bn

# 증강 세기 (aug.py 설명 참고): 회전 ±30°, 크기·종횡비는 로그 범위, 이동 ±4px, 탄성 1.5px,
# 굵게 25%·얇게 15% 확률, 솔트앤페퍼 밀도 0~30%
AUG = dict(rot=30, scale=0.25, aspect=0.15, shear=0.2, shift=4, elastic=1.5,
           p_dilate=0.25, p_erode=0.15, noise=0.30,
           # 2026-12-09 공지 대응 증강 (기본 0 = 끔 → 예전 실험 그대로 재현): 잘림·작은 획·대각선
           p_crop=0.0, crop_lo=0.1, crop_hi=0.4, p_strokes=0.0, p_diag=0.0,
           # 2026-12-09 (#12) 증강 다양화 (기본 0 = 끔): 원근·휘기, 흐림 굵기, 지우는 잘림, 모든 방향 직선, 곡선·점, 덩어리·가우시안 노이즈
           p_persp=0.0, p_blurthr=0.0, p_erase=0.0, p_lines=0.0, p_curves=0.0, p_clump=0.0, p_gauss=0.0,
           # 2026-12-10 (#20) 굵은 직선 여러 개 (lines_k=0 이면 예전 방식 그대로)
           lines_k=0, lines_wlo=1.0, lines_whi=4.0,
           # 2026-12-10 (#23) 덩어리 노이즈 크기 2~clump_smax px, 굵게 한 것 중 일부 한 번 더 (0 이면 예전 그대로)
           clump_smax=2, p_dilate2=0.0,
           # 2026-12-11 (#41) 정규화된 S×S 화면에서 획 굵기 흔들기: p_wjit 확률로 a~U(-wjit,wjit) 만큼 굵게·얇게 (0 이면 끔)
           p_wjit=0.0, wjit=1.0,
           # 2026-12-13 (#57) 뼈대로 깎아 1~3번 굵게 다시 그리기 (0 이면 끔)
           p_redraw=0.0)
# 모델 구조 목록. 최종 모델은 "c3" (32×32 입력 → 합성곱 6층 → FC 2층, 파라미터 820,094개).
# "small" 은 만들어 두었지만 실험에 쓰지 않았다.
ARCH = {
    "c3": [("conv", 32), ("bn",), ("relu",), ("conv", 32), ("bn",), ("relu",), ("pool",),
           ("conv", 64), ("bn",), ("relu",), ("conv", 64), ("bn",), ("relu",), ("pool",),
           ("conv", 128), ("bn",), ("relu",), ("conv", 128), ("bn",), ("relu",), ("pool",),
           ("flat",), ("drop", 0.4), ("fc", 256), ("bn",), ("relu",), ("drop", 0.3), ("fc", 30)],
    # 2026-12-10 (#22) c3 의 채널을 1.5배 (48/96/192). 층 종류는 같고 폭만 넓힘 → 계산량 약 2.25배, 파라미터 약 143만.
    "c3w": [("conv", 48), ("bn",), ("relu",), ("conv", 48), ("bn",), ("relu",), ("pool",),
            ("conv", 96), ("bn",), ("relu",), ("conv", 96), ("bn",), ("relu",), ("pool",),
            ("conv", 192), ("bn",), ("relu",), ("conv", 192), ("bn",), ("relu",), ("pool",),
            ("flat",), ("drop", 0.4), ("fc", 256), ("bn",), ("relu",), ("drop", 0.3), ("fc", 30)],
    # 2026-12-10 (#22) 사용자 요청으로 2배 (64/128/256). 계산량 약 4배.
    "c3x2": [("conv", 64), ("bn",), ("relu",), ("conv", 64), ("bn",), ("relu",), ("pool",),
             ("conv", 128), ("bn",), ("relu",), ("conv", 128), ("bn",), ("relu",), ("pool",),
             ("conv", 256), ("bn",), ("relu",), ("conv", 256), ("bn",), ("relu",), ("pool",),
             ("flat",), ("drop", 0.4), ("fc", 256), ("bn",), ("relu",), ("drop", 0.3), ("fc", 30)],
    # 2026-12-10 (#24) 3배 (96/192/384). 계산량 약 9배, 파라미터 약 420만 (model.pkl 약 17MB).
    "c3x3": [("conv", 96), ("bn",), ("relu",), ("conv", 96), ("bn",), ("relu",), ("pool",),
             ("conv", 192), ("bn",), ("relu",), ("conv", 192), ("bn",), ("relu",), ("pool",),
             ("conv", 384), ("bn",), ("relu",), ("conv", 384), ("bn",), ("relu",), ("pool",),
             ("flat",), ("drop", 0.4), ("fc", 256), ("bn",), ("relu",), ("drop", 0.3), ("fc", 30)],
    # 2026-12-10 (#25) 4배 (128/256/512). 계산량 약 16배, 파라미터 6,683,294개 (model.pkl 약 26.8MB, 한도 30MB).
    # v5 제출 모델이 이 구조. 1배→2배→3배→4배로 키울수록 dev A 오답이 20→12→9→8장으로 줄었고,
    # 학습 정확도가 증강 데이터에서 80% 정도라 크기를 키워도 외우기(과적합) 신호는 없었다 (#22·#24·#25).
    "c3x4": [("conv", 128), ("bn",), ("relu",), ("conv", 128), ("bn",), ("relu",), ("pool",),
             ("conv", 256), ("bn",), ("relu",), ("conv", 256), ("bn",), ("relu",), ("pool",),
             ("conv", 512), ("bn",), ("relu",), ("conv", 512), ("bn",), ("relu",), ("pool",),
             ("flat",), ("drop", 0.4), ("fc", 256), ("bn",), ("relu",), ("drop", 0.3), ("fc", 30)],
    # (12/13 #60) c3x4 의 채널을 5배 (160/320/640): 4배까지 넓힐수록 좋아졌고, float16 저장이면 30MB 안 (약 22MB)
    "c3x5": [("conv", 160), ("bn",), ("relu",), ("conv", 160), ("bn",), ("relu",), ("pool",),
             ("conv", 320), ("bn",), ("relu",), ("conv", 320), ("bn",), ("relu",), ("pool",),
             ("conv", 640), ("bn",), ("relu",), ("conv", 640), ("bn",), ("relu",), ("pool",),
             ("flat",), ("drop", 0.4), ("fc", 256), ("bn",), ("relu",), ("drop", 0.3), ("fc", 30)],
    # (12/14 #63) c3x4 를 깊게: 블록마다 합성곱 3개 (폭은 4배 그대로). 파라미터 약 1,096만, float16 약 22MB
    "c3x4deep": [("conv", 128), ("bn",), ("relu",), ("conv", 128), ("bn",), ("relu",), ("conv", 128), ("bn",), ("relu",), ("pool",),
                 ("conv", 256), ("bn",), ("relu",), ("conv", 256), ("bn",), ("relu",), ("conv", 256), ("bn",), ("relu",), ("pool",),
                 ("conv", 512), ("bn",), ("relu",), ("conv", 512), ("bn",), ("relu",), ("conv", 512), ("bn",), ("relu",), ("pool",),
                 ("flat",), ("drop", 0.4), ("fc", 256), ("bn",), ("relu",), ("drop", 0.3), ("fc", 30)],
    # (12/18 #75) c3x4deep 을 더 깊게: 블록마다 합성곱 4개 (VGG16·19 방향). 처음부터는 시간이 모자라 e38 에 항등 층을 끼워 넣어 이어 학습 (scripts/make_deeper.py)
    "c3x4deep4": [("conv", 128), ("bn",), ("relu",), ("conv", 128), ("bn",), ("relu",), ("conv", 128), ("bn",), ("relu",), ("conv", 128), ("bn",), ("relu",), ("pool",),
                  ("conv", 256), ("bn",), ("relu",), ("conv", 256), ("bn",), ("relu",), ("conv", 256), ("bn",), ("relu",), ("conv", 256), ("bn",), ("relu",), ("pool",),
                  ("conv", 512), ("bn",), ("relu",), ("conv", 512), ("bn",), ("relu",), ("conv", 512), ("bn",), ("relu",), ("conv", 512), ("bn",), ("relu",), ("pool",),
                  ("flat",), ("drop", 0.4), ("fc", 256), ("bn",), ("relu",), ("drop", 0.3), ("fc", 30)],
    # (12/13 #56) c3x4 + MixStyle (첫째·둘째 블록 뒤, 확률 0.5): 처음 보는 폰트 스타일 대응. 예측 때는 c3x4 와 같은 계산, 크기 같음
    "c3x4m": [("conv", 128), ("bn",), ("relu",), ("conv", 128), ("bn",), ("relu",), ("pool",), ("mix", 0.5),
              ("conv", 256), ("bn",), ("relu",), ("conv", 256), ("bn",), ("relu",), ("pool",), ("mix", 0.5),
              ("conv", 512), ("bn",), ("relu",), ("conv", 512), ("bn",), ("relu",), ("pool",),
              ("flat",), ("drop", 0.4), ("fc", 256), ("bn",), ("relu",), ("drop", 0.3), ("fc", 30)],
    # (12/12 #47) c3x4 의 flatten 대신 전역 평균 풀링(gap): 위치마다의 가중치가 없어져 위치·크기 변화에 덜 민감, 모델 크기도 작아짐
    "c3x4g": [("conv", 128), ("bn",), ("relu",), ("conv", 128), ("bn",), ("relu",), ("pool",),
              ("conv", 256), ("bn",), ("relu",), ("conv", 256), ("bn",), ("relu",), ("pool",),
              ("conv", 512), ("bn",), ("relu",), ("conv", 512), ("bn",), ("relu",), ("pool",),
              ("gap",), ("drop", 0.4), ("fc", 256), ("bn",), ("relu",), ("drop", 0.3), ("fc", 30)],
    # (12/12 #48) c3x4 와 같고 드롭아웃만 0.4/0.3 → 0.2/0.1 (학습 정확도가 80% 안팎이라 규제가 지나칠 수 있음)
    "c3x4d": [("conv", 128), ("bn",), ("relu",), ("conv", 128), ("bn",), ("relu",), ("pool",),
              ("conv", 256), ("bn",), ("relu",), ("conv", 256), ("bn",), ("relu",), ("pool",),
              ("conv", 512), ("bn",), ("relu",), ("conv", 512), ("bn",), ("relu",), ("pool",),
              ("flat",), ("drop", 0.2), ("fc", 256), ("bn",), ("relu",), ("drop", 0.1), ("fc", 30)],
    "small": [("conv", 16), ("bn",), ("relu",), ("pool",), ("conv", 32), ("bn",), ("relu",), ("pool",),
              ("conv", 64), ("bn",), ("relu",), ("pool",), ("flat",), ("drop", 0.3), ("fc", 128), ("relu",), ("fc", 30)],
}
# 기본 설정. 명령줄에서 key=value 로 바꾼다 (예: epochs=20 holdout=0 seed=1 aug=0).
#   batch 128 = shards 8 × 16장, lr 은 최대 학습률, wd 는 weight decay, smooth 는 라벨 스무딩,
#   S·R 은 전처리 출력 크기와 정규화 반경. 실험에서는 모두 epochs=20 으로 돌렸다 (기본값 40 은 안 씀).
CFG = dict(arch="c3", epochs=40, batch=128, shards=8, lr=2e-3, wd=5e-4, smooth=0.1, S=32, R=6.5, seed=0, ema=0.0,
           aug=1, holdout=1, prep_robust=0, prep_med=1, prep_deskew=0,
           prep_slant=0, prep_aspect=0.0, prep_dethin=0, prep_stroke=0, prep_wnorm=0.0, prep_skel=0, ft_epochs=0, ft_scale=0.5,
           ckpt=1,   # (12/12) 1 = 에폭마다 tmp/runs/이름/ckpt.pkl 저장, 같은 이름으로 다시 실행하면 이어서 학습
           # split: holdout=1 일 때 쓸 분할 파일 tmp/{split}.npz. "style_split" = 필체 묶음 떼어 내기 (near 대응)
           # (12/13 #61) Mixup/CutMix: 조각(16장)마다 mix_p 확률로 섞음, λ~Beta(mix_alpha), 그중 cutmix_p 는 CutMix. 0 이면 끔 (예전과 같음)
           mix_p=0.0, mix_alpha=0.2, cutmix_p=0.5,
           # (12/13 #62) ema_ramp=1: 예전 식 d=min(ema,(1+t)/(10+t)) / 0: 처음부터 d=ema (설정값을 실제로 씀)
           ema_ramp=1,
           # (12/14 #64) 자기 증류: teacher = 선생 model.pkl 경로 (ROOT 기준, "" 이면 끔). 손실 = (1−kd_alpha)·CE(정답) + kd_alpha·T²·KL(선생‖학생, 온도 kd_T)
           teacher="", kd_alpha=0.5, kd_T=2.0,
           # (12/15 #67) init = 시작 가중치 model.pkl 경로 (ROOT 기준, "" 이면 무작위 초기화). 이어서 더 학습(웜 리스타트)용:
           #   가중치(EMA 평균 가중치, BN 이동평균 포함)만 가져오고 AdamW 상태·학습률 일정·EMA 는 새로 시작 (epochs·lr 은 이번 실행 값)
           init="",
           split="val_split", **{f"aug_{k}": v for k, v in AUG.items()})


def load(n):
    d = np.load(os.path.join(ROOT, "data", f"{n}.npz")); return d["X"], d["y"].astype(np.int64)


ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

_RANGE_KEYS = ("rot", "scale", "aspect", "shear", "shift", "elastic", "noise")


def aug_for_epoch(aug, cfg, ep):
    """(2026-12-11 #44) 마지막 ft_epochs 에폭은 증강을 약하게: 확률(p_*)과 변형 범위(회전·크기·종횡비·기울임·이동·탄성·노이즈)에 ft_scale 을 곱함.
    ft_epochs=0 (기본) 이면 항상 원래 증강 → 예전 실험 그대로."""
    if cfg["ft_epochs"] <= 0 or ep < cfg["epochs"] - cfg["ft_epochs"]:
        return aug
    return {k: (v * cfg["ft_scale"] if (k.startswith("p_") or k in _RANGE_KEYS) else v) for k, v in aug.items()}

_inp = lambda a: a[..., None] if a.ndim == 3 else a   # (#43) [N,S,S] → [N,S,S,1], 2채널 [N,S,S,2] 는 그대로


def mix_batch(x, y, seed, cfg, xp=np):
    """(12/13 #61) Mixup/CutMix. 반환 (x, 섞을 상대 라벨 또는 None, λ). mix_p=0 이면 난수를 쓰지 않고 그대로 돌려줌 (예전 결과 그대로).
    Mixup: x = λ·x + (1−λ)·x[perm]. CutMix: 무작위 네모(넓이 약 1−λ)를 x[perm] 의 같은 자리로 바꾸고 λ 를 실제 넓이로 고침.
    손실은 λ·CE(정답) + (1−λ)·CE(상대 정답). 섞기용 난수는 드롭아웃 난수와 따로 (seed+7919)."""
    if cfg["mix_p"] <= 0:
        return x, None, 1.0
    r = np.random.default_rng(int(seed) + 7919)
    if r.random() >= cfg["mix_p"]:
        return x, None, 1.0
    n = len(x); pm = r.permutation(n); lam = float(r.beta(cfg["mix_alpha"], cfg["mix_alpha"]))
    x2 = x[xp.asarray(pm)]
    if r.random() < cfg["cutmix_p"]:
        H, W = x.shape[1], x.shape[2]; h, w = int(H * np.sqrt(1 - lam)), int(W * np.sqrt(1 - lam))
        cy, cx = int(r.integers(0, H)), int(r.integers(0, W))
        y0, y1, x0, x1 = max(cy - h // 2, 0), min(cy + h - h // 2, H), max(cx - w // 2, 0), min(cx + w - w // 2, W)
        x = x.copy(); x[:, y0:y1, x0:x1] = x2[:, y0:y1, x0:x1]; lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)
    else:
        x = (lam * x + (1 - lam) * x2).astype(x.dtype)
    return x, y[xp.asarray(pm)], lam


def mixed_ce(lo, y, y2, lam, smooth):
    """(12/13 #61) 섞은 배치의 손실·기울기: λ·CE(y) + (1−λ)·CE(y2). y2 가 None 이면 보통 손실."""
    if y2 is None:
        return softmax_ce(lo, y, smooth)
    l1, d1 = softmax_ce(lo, y, smooth); l2, d2 = softmax_ce(lo, y2, smooth)
    return lam * l1 + (1 - lam) * l2, lam * d1 + (1 - lam) * d2


def distill_ce(lo, y, smooth, tlo, alpha, T):
    """(12/14 #64) 자기 증류 손실·기울기. 반환 (손실, dL/dlo).
    (1−α)·CE(정답, 라벨 스무딩) + α·T²·KL(p_t ‖ p_s), p = softmax(logit / T). 선생 logit tlo 는 상수.
    KL 항의 기울기 = α·T·(p_s − p_t) / N  (T² 를 곱해 두면 온도와 상관없이 기울기 크기가 비슷해짐, Hinton 2015)."""
    import nn as _nn; xp = _nn.np                       # GPU 판에서는 cupy
    l1, d1 = softmax_ce(lo, y, smooth)
    def sm(z):
        z = z / T; z = z - z.max(1, keepdims=True); e = xp.exp(z); return e / e.sum(1, keepdims=True)
    ps, pt = sm(lo), sm(tlo); n = lo.shape[0]
    kd = T * T * (pt * (xp.log(pt + 1e-12) - xp.log(ps + 1e-12))).sum() / n
    return (1 - alpha) * l1 + alpha * kd, (1 - alpha) * d1 + alpha * T * (ps - pt) / n


def load_teacher(cfg, S, R, xp=np):
    """(12/14 #64) 선생 모델 (spec, params) 읽기. 전처리 설정(S, R)이 학생과 같아야 같은 입력을 씀. float16 이면 float32 로."""
    if not cfg["teacher"]:
        return None
    tm = pickle.load(open(os.path.join(ROOT, cfg["teacher"]), "rb"))
    assert tm["S"] == S and abs(tm["R"] - R) < 1e-9, "선생 모델의 전처리 크기가 다름"
    return tm["spec"], {k: xp.asarray(v.astype(np.float32)) for k, v in tm["params"].items()}


def load_init(cfg, spec, S, R):
    """(12/15 #67) 시작 가중치 읽기. 구조(spec)·전처리 크기(S, R)가 같아야 함. float16 저장본이면 float32 로. 없으면 None."""
    if not cfg["init"]:
        return None
    im = pickle.load(open(os.path.join(ROOT, cfg["init"]), "rb"))
    assert [tuple(l) for l in im["spec"]] == [tuple(l) for l in spec], "시작 모델의 구조가 다름"
    assert im["S"] == S and abs(im["R"] - R) < 1e-9, "시작 모델의 전처리 크기가 다름"
    return {k: np.asarray(v, dtype=np.float32) for k, v in im["params"].items()}


def logits(spec, p, X, bs=500):
    return np.concatenate([forward(spec, p, _inp(X[s:s + bs])) for s in range(0, len(X), bs)])


def main():
    name = sys.argv[1]; cfg = dict(CFG)
    for kv in sys.argv[2:]:
        k, v = kv.split("="); cfg[k] = type(CFG[k])(v)
    aug = {k: cfg[f"aug_{k}"] for k in AUG}
    out = os.path.join(ROOT, "tmp", "runs", name); os.makedirs(out, exist_ok=True)
    # (12/12) 이어하기: 에폭마다 ckpt.pkl 에 학습 상태를 저장. 같은 이름으로 다시 실행하면 거기서부터 이어서 학습.
    ckpt_path = os.path.join(out, "ckpt.pkl")
    ck = pickle.load(open(ckpt_path, "rb")) if os.path.exists(ckpt_path) else None
    if ck is not None and (any(cfg.get(k) != v for k, v in ck["cfg"].items()) or any(cfg[k] != CFG[k] for k in cfg if k not in ck["cfg"])):   # (12/13) 그 뒤 추가된 설정은 기본값이면 같다고 봄
        raise SystemExit("ckpt.pkl 의 설정이 지금 인자와 다름 → 이어하지 않음")
    logf = open(os.path.join(out, "log.txt"), "a" if ck else "w", encoding="utf-8")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(json.dumps(cfg, ensure_ascii=False) if ck is None else f"resume from ep {ck['ep']} ({time.strftime('%m-%d %H:%M')})")
    rng = np.random.default_rng(cfg["seed"])
    Xtr, ytr = load("train")
    S, R = cfg["S"], cfg["R"]
    PK = dict(robust=bool(cfg["prep_robust"]), med=cfg["prep_med"], deskew=bool(cfg["prep_deskew"]),
              slant=bool(cfg["prep_slant"]), aspect=cfg["prep_aspect"], dethin=bool(cfg["prep_dethin"]), stroke=cfg["prep_stroke"],
              wnorm=cfg["prep_wnorm"], skel=bool(cfg["prep_skel"]))   # 전처리 옵션 (prep.preprocess 설명)
    val = {}
    if cfg["holdout"]:
        sp = np.load(os.path.join(ROOT, "tmp", f"{cfg['split']}.npz"))
        val = {"vnear": (preprocess(Xtr[sp["val"]], S, R, **PK), ytr[sp["val"]]),
               "vfar": (preprocess(sp["Xfar"], S, R, **PK), ytr[sp["val"]])}
        if "Xmild" in sp.files:                            # style_split: 못 본 필체 + 공지 변경점 약하게
            val["vmild"] = (preprocess(sp["Xmild"], S, R, **PK), ytr[sp["val"]])
        hard = os.path.join(ROOT, "tmp", "val_hard.npz")   # 공지 변경점을 강하게 흉내 낸 검증셋 (val_split 의 990장 기준)
        if os.path.exists(hard) and cfg["split"] == "val_split":
            val["vhard"] = (preprocess(np.load(hard)["X"], S, R, **PK), ytr[sp["val"]])
        Xtr, ytr = Xtr[sp["tr"]], ytr[sp["tr"]]
    # 증강의 출발점: 노이즈를 지운 64×64 잉크맵 (한 번만 계산해 두고 매 에폭 다르게 변형)
    inkb = median3(1.0 - Xtr.reshape(-1, 64, 64).astype(np.float32))
    # 증강을 끈 실험(#3)에서는 전처리만 한 이미지를 매 에폭 그대로 쓴다
    Ptr_clean = preprocess(Xtr, S, R, **PK) if not cfg["aug"] else None
    spec = ARCH[cfg["arch"]]
    TEA = load_teacher(cfg, S, R)   # (#64) 자기 증류 선생 (없으면 None)
    p = init_params(spec, (S, S, 2 if PK["skel"] else 1), rng)
    P0 = load_init(cfg, spec, S, R)   # (#67) 시작 가중치 (init 이 "" 면 None → 무작위 초기화 그대로)
    if P0 is not None:
        assert set(P0) == set(p) and all(P0[k].shape == p[k].shape for k in p), "시작 모델의 가중치 모양이 다름"
        p = P0
    opt = AdamW(p, lr=cfg["lr"], wd=cfg["wd"])
    N = len(ytr); steps = cfg["epochs"] * ((N + cfg["batch"] - 1) // cfg["batch"]); step = 0
    pool = ThreadPoolExecutor(cfg["shards"])
    E = None   # (#32) EMA 가중치 (cfg ema>0 일 때만)
    ep0 = 0
    if ck is not None:   # 저장해 둔 상태로 되돌림 (난수 상태까지 → 끊기지 않은 실행과 같은 증강·배치 순서)
        p, E, step, ep0 = ck["p"], ck["E"], ck["step"], ck["ep"]
        opt.m, opt.v, opt.t = ck["m"], ck["v"], ck["t"]; rng.bit_generator.state = ck["rng"]
    for ep in range(ep0, cfg["epochs"]):
        t0 = time.time()
        P = augment_and_prep(inkb, rng, aug_for_epoch(aug, cfg, ep), S, R, **PK) if cfg["aug"] else Ptr_clean
        idx = rng.permutation(N); tl = 0; tc = 0
        for s in range(0, N, cfg["batch"]):
            bi = idx[s:s + cfg["batch"]]
            # 학습률: 처음 300스텝은 0 에서 천천히 올리고(warm-up, 초반 폭주 방지),
            # 그 뒤 코사인 곡선으로 0 까지 줄인다 (끝으로 갈수록 작은 보폭으로 다듬기).
            lr = cfg["lr"] * min(1.0, (step + 1) / 300) * 0.5 * (1 + np.cos(np.pi * step / steps))
            opt.lr = lr; step += 1
            parts = np.array_split(bi, cfg["shards"])   # 128장 → 16장 × 8조각

            # 조각 하나를 맡은 스레드가 하는 일: 순전파 → 손실 → 역전파.
            # 손실이 조각 크기로 평균돼 있으므로 (조각 크기 / 배치 크기) 를 곱해 두면
            # 8개 기울기를 그냥 더했을 때 "배치 128장 전체의 평균 기울기" 가 된다.
            def job(k):
                r = np.random.default_rng(rng_seeds[k]); c = {}; sb = parts[k]
                xb, y2, lam = mix_batch(P[sb], ytr[sb], rng_seeds[k], cfg)   # (#61) mix_p=0 이면 P[sb] 그대로
                lo = forward(spec, p, _inp(xb), train=True, rng=r, cache=c)
                if TEA is None:
                    loss, d = mixed_ce(lo, ytr[sb], y2, lam, cfg["smooth"])
                else:   # (#64) 같은 입력에 선생 모델 (예측 모드) 의 logit
                    loss, d = distill_ce(lo, ytr[sb], cfg["smooth"], forward(TEA[0], TEA[1], _inp(xb)), cfg["kd_alpha"], cfg["kd_T"])
                return c, backward(spec, p, c, d.astype(np.float32) * (len(sb) / len(bi))), loss * len(sb), (lo.argmax(1) == ytr[sb]).sum()
            rng_seeds = rng.integers(0, 2**31, len(parts))   # 조각별 드롭아웃 난수 시드 (재현 가능하게)
            res = list(pool.map(job, range(len(parts))))     # 8개 스레드 동시 실행, 결과는 조각 순서대로
            g = {k: sum(r[1][k] for r in res) for k in res[0][1]}
            opt.step(p, g); update_bn(spec, p, [r[0] for r in res])
            # (#32) 가중치 이동평균(EMA): E ← d·E + (1−d)·p. 마지막 몇천 스텝 가중치의 평균이라
            #   학습률·미니배치 때문에 생기는 흔들림이 줄어든다. 모델은 여전히 하나 (앙상블 아님).
            #   d = min(ema, (1+t)/(10+t)) → 처음엔 d 가 작아 현재 가중치를 빨리 따라가고, 점점 ema(0.999)로.
            #   BN 이동평균(rm·rv)은 update_bn 이 p 안에서 갱신하므로 E 에도 같이 평균된다.
            if cfg["ema"] > 0:
                d = min(cfg["ema"], (1 + step) / (10 + step)) if cfg["ema_ramp"] else cfg["ema"]   # (#62) ema_ramp=0 이면 처음부터 설정값
                E = {k: v.copy() for k, v in p.items()} if E is None else {k: (d * E[k] + (1 - d) * p[k]).astype(p[k].dtype) for k in p}
            loss = sum(r[2] for r in res) / len(bi); correct = sum(r[3] for r in res)
            tl += loss * len(bi); tc += correct
        msg = f"ep {ep + 1:3d} loss {tl / N:.4f} trainacc {tc / N:.4f}"
        # 검증: 정확도와 NLL(= -log 정답 확률의 평균, log-softmax 로 계산)
        for n, (Pv, yv) in val.items():
            z = logits(spec, E if E is not None else p, Pv); z = z - z.max(1, keepdims=True)
            nll = -(z[np.arange(len(yv)), yv] - np.log(np.exp(z).sum(1))).mean()
            msg += f" {n} {(z.argmax(1) == yv).mean():.4f} nll {nll:.3f}"
        log(msg + f" lr {lr:.2e} {time.time() - t0:.0f}s")
        if cfg["ckpt"]:   # 임시 파일에 쓴 뒤 바꿔치기 → 저장 중에 끊겨도 예전 ckpt 는 남음
            with open(ckpt_path + ".tmp", "wb") as f:
                pickle.dump(dict(cfg=cfg, p=p, E=E, step=step, ep=ep + 1, m=opt.m, v=opt.v, t=opt.t, rng=rng.bit_generator.state), f)
            os.replace(ckpt_path + ".tmp", ckpt_path)
    # 저장 형식 = submission.py 가 읽는 형식 (spec, 전처리 크기 S·R, 가중치, 학습 설정)
    model = dict(spec=spec, S=S, R=R, params=E if E is not None else p, cfg=cfg, **PK)   # EMA 를 켰으면 평균 가중치를 저장
    with open(os.path.join(out, "model.pkl"), "wb") as f: pickle.dump(model, f)
    log(f"saved {os.path.getsize(os.path.join(out, 'model.pkl')) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
