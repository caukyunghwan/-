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
           p_persp=0.0, p_blurthr=0.0, p_erase=0.0, p_lines=0.0, p_curves=0.0, p_clump=0.0, p_gauss=0.0)
# 모델 구조 목록. 최종 모델은 "c3" (32×32 입력 → 합성곱 6층 → FC 2층, 파라미터 820,094개).
# "small" 은 만들어 두었지만 실험에 쓰지 않았다.
ARCH = {
    "c3": [("conv", 32), ("bn",), ("relu",), ("conv", 32), ("bn",), ("relu",), ("pool",),
           ("conv", 64), ("bn",), ("relu",), ("conv", 64), ("bn",), ("relu",), ("pool",),
           ("conv", 128), ("bn",), ("relu",), ("conv", 128), ("bn",), ("relu",), ("pool",),
           ("flat",), ("drop", 0.4), ("fc", 256), ("bn",), ("relu",), ("drop", 0.3), ("fc", 30)],
    "small": [("conv", 16), ("bn",), ("relu",), ("pool",), ("conv", 32), ("bn",), ("relu",), ("pool",),
              ("conv", 64), ("bn",), ("relu",), ("pool",), ("flat",), ("drop", 0.3), ("fc", 128), ("relu",), ("fc", 30)],
}
# 기본 설정. 명령줄에서 key=value 로 바꾼다 (예: epochs=20 holdout=0 seed=1 aug=0).
#   batch 128 = shards 8 × 16장, lr 은 최대 학습률, wd 는 weight decay, smooth 는 라벨 스무딩,
#   S·R 은 전처리 출력 크기와 정규화 반경. 실험에서는 모두 epochs=20 으로 돌렸다 (기본값 40 은 안 씀).
CFG = dict(arch="c3", epochs=40, batch=128, shards=8, lr=2e-3, wd=5e-4, smooth=0.1, S=32, R=6.5, seed=0,
           aug=1, holdout=1, prep_robust=0, prep_med=1, prep_deskew=0,
           prep_slant=0, prep_aspect=0.0, prep_dethin=0, prep_stroke=0,
           # split: holdout=1 일 때 쓸 분할 파일 tmp/{split}.npz. "style_split" = 필체 묶음 떼어 내기 (near 대응)
           split="val_split", **{f"aug_{k}": v for k, v in AUG.items()})


def load(n):
    d = np.load(os.path.join(ROOT, "data", f"{n}.npz")); return d["X"], d["y"].astype(np.int64)


ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def logits(spec, p, X, bs=500):
    return np.concatenate([forward(spec, p, X[s:s + bs, ..., None]) for s in range(0, len(X), bs)])


def main():
    name = sys.argv[1]; cfg = dict(CFG)
    for kv in sys.argv[2:]:
        k, v = kv.split("="); cfg[k] = type(CFG[k])(v)
    aug = {k: cfg[f"aug_{k}"] for k in AUG}
    out = os.path.join(ROOT, "tmp", "runs", name); os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "w", encoding="utf-8")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(json.dumps(cfg, ensure_ascii=False))
    rng = np.random.default_rng(cfg["seed"])
    Xtr, ytr = load("train")
    S, R = cfg["S"], cfg["R"]
    PK = dict(robust=bool(cfg["prep_robust"]), med=cfg["prep_med"], deskew=bool(cfg["prep_deskew"]),
              slant=bool(cfg["prep_slant"]), aspect=cfg["prep_aspect"], dethin=bool(cfg["prep_dethin"]), stroke=cfg["prep_stroke"])   # 전처리 옵션 (prep.preprocess 설명)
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
    p = init_params(spec, (S, S, 1), rng)
    opt = AdamW(p, lr=cfg["lr"], wd=cfg["wd"])
    N = len(ytr); steps = cfg["epochs"] * ((N + cfg["batch"] - 1) // cfg["batch"]); step = 0
    pool = ThreadPoolExecutor(cfg["shards"])
    for ep in range(cfg["epochs"]):
        t0 = time.time()
        P = augment_and_prep(inkb, rng, aug, S, R, **PK) if cfg["aug"] else Ptr_clean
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
                lo = forward(spec, p, P[sb][..., None], train=True, rng=r, cache=c)
                loss, d = softmax_ce(lo, ytr[sb], cfg["smooth"])
                return c, backward(spec, p, c, d.astype(np.float32) * (len(sb) / len(bi))), loss * len(sb), (lo.argmax(1) == ytr[sb]).sum()
            rng_seeds = rng.integers(0, 2**31, len(parts))   # 조각별 드롭아웃 난수 시드 (재현 가능하게)
            res = list(pool.map(job, range(len(parts))))     # 8개 스레드 동시 실행, 결과는 조각 순서대로
            g = {k: sum(r[1][k] for r in res) for k in res[0][1]}
            opt.step(p, g); update_bn(spec, p, [r[0] for r in res])
            loss = sum(r[2] for r in res) / len(bi); correct = sum(r[3] for r in res)
            tl += loss * len(bi); tc += correct
        msg = f"ep {ep + 1:3d} loss {tl / N:.4f} trainacc {tc / N:.4f}"
        # 검증: 정확도와 NLL(= -log 정답 확률의 평균, log-softmax 로 계산)
        for n, (Pv, yv) in val.items():
            z = logits(spec, p, Pv); z = z - z.max(1, keepdims=True)
            nll = -(z[np.arange(len(yv)), yv] - np.log(np.exp(z).sum(1))).mean()
            msg += f" {n} {(z.argmax(1) == yv).mean():.4f} nll {nll:.3f}"
        log(msg + f" lr {lr:.2e} {time.time() - t0:.0f}s")
    # 저장 형식 = submission.py 가 읽는 형식 (spec, 전처리 크기 S·R, 가중치, 학습 설정)
    model = dict(spec=spec, S=S, R=R, params=p, cfg=cfg, **PK)
    with open(os.path.join(out, "model.pkl"), "wb") as f: pickle.dump(model, f)
    log(f"saved {os.path.getsize(os.path.join(out, 'model.pkl')) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
