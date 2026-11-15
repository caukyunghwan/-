"""로컬 채점기 — 서버 채점 방식을 흉내 낸다.

사용:
    py -3 scripts/evaluate.py <제출 폴더>            # submission.py + model.pkl 이 든 폴더
    py -3 scripts/evaluate.py <제출 폴더> --train    # train 점수도 함께
    py -3 scripts/evaluate.py --selftest             # ARI 구현 검증

하는 일:
1. submission.py 의 import 를 검사(numpy·표준 라이브러리 일부 외에는 경고).
2. model.pkl 을 pickle.load 하고 predict(model, X) 만 호출.
3. 출력 형식(shape [N], 정수형, 값 0..4) 확인, 실행 시간 측정(서버 제한 60초).
4. ARI*100 을 소수 첫째자리로 반올림해 near / far / 최종(평균) 출력.
"""

import argparse
import ast
import importlib.util
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
K = 5
TIME_LIMIT = 60.0
# predict 에서 써도 된다고 보는 모듈(규약: numpy + 표준 라이브러리 일부). 확실하지 않은 건 경고만 한다.
ALLOWED_IMPORTS = {"numpy", "math", "pickle", "os", "time", "itertools", "functools", "typing", "__future__"}


# ---------------------------------------------------------------- ARI
def comb2(x):
    x = np.asarray(x, dtype=np.float64)
    return x * (x - 1.0) / 2.0


def adjusted_rand_index(labels_true, labels_pred):
    """ARI (Hubert & Arabie). 라벨 순열에 불변."""
    a = np.asarray(labels_true).ravel()
    b = np.asarray(labels_pred).ravel()
    if a.shape != b.shape:
        raise ValueError(f"길이 불일치: {a.shape} vs {b.shape}")
    n = a.size
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    na, nb = ai.max() + 1, bi.max() + 1
    table = np.bincount(ai * nb + bi, minlength=na * nb).reshape(na, nb)

    sum_ij = comb2(table).sum()
    sum_a = comb2(table.sum(axis=1)).sum()
    sum_b = comb2(table.sum(axis=0)).sum()
    expected = sum_a * sum_b / comb2(n)
    max_index = (sum_a + sum_b) / 2.0
    if max_index == expected:  # 둘 다 군집 1개뿐인 경우 등
        return 1.0
    return float((sum_ij - expected) / (max_index - expected))


def ari_bruteforce(a, b):
    """검증용: 모든 표본 쌍을 직접 세서 ARI 계산 (작은 N 에서만)."""
    a, b = np.asarray(a), np.asarray(b)
    i, j = np.triu_indices(a.size, k=1)
    same_a = a[i] == a[j]
    same_b = b[i] == b[j]
    m = float(i.size)
    both = np.sum(same_a & same_b)
    pa, pb = np.sum(same_a), np.sum(same_b)
    expected = pa * pb / m
    max_index = (pa + pb) / 2.0
    if max_index == expected:
        return 1.0
    return float((both - expected) / (max_index - expected))


def score(ari):
    """100 * max(0, ARI), 소수 첫째자리 반올림(0.05 → 0.1 방식)."""
    return float(np.floor(100.0 * max(0.0, ari) * 10.0 + 0.5) / 10.0)


def selftest():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, size=300)
    perm = np.array([3, 0, 4, 1, 2])
    checks = [
        ("같은 라벨", adjusted_rand_index(y, y), 1.0),
        ("라벨 순열", adjusted_rand_index(y, perm[y]), 1.0),
    ]
    for name, got, want in checks:
        print(f"  {name:10s} ARI={got:.6f} (기대 {want})")
        assert abs(got - want) < 1e-12
    max_diff = 0.0
    for t in range(200):
        n = int(rng.integers(5, 120))
        a = rng.integers(0, int(rng.integers(1, 7)), size=n)
        b = a.copy()
        flip = rng.random(n) < rng.random()
        b[flip] = rng.integers(0, 6, size=flip.sum())
        max_diff = max(max_diff, abs(adjusted_rand_index(a, b) - ari_bruteforce(a, b)))
    print(f"  무작위 200건: 쌍 직접 세기와의 최대 차이 = {max_diff:.2e}")
    assert max_diff < 1e-9
    rand = [adjusted_rand_index(rng.integers(0, 5, 600), rng.integers(0, 5, 600)) for _ in range(200)]
    print(f"  무작위 라벨끼리 ARI 평균 = {np.mean(rand):+.4f} (0 근처여야 함)")
    print("selftest 통과")


# ---------------------------------------------------------------- 제출물 실행
def check_imports(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return sorted(found), sorted(found - ALLOWED_IMPORTS)


def load_submission(sub_dir):
    sub_py = os.path.join(sub_dir, "submission.py")
    spec = importlib.util.spec_from_file_location("submission", sub_py)
    module = importlib.util.module_from_spec(spec)
    sys.modules["submission"] = module  # 사용자 클래스 pickle 이 submission 모듈을 찾을 수 있게
    spec.loader.exec_module(module)
    with open(os.path.join(sub_dir, "model.pkl"), "rb") as f:
        model = pickle.load(f)
    return module, model


def run_one(module, model, name):
    d = np.load(os.path.join(DATA_DIR, f"{name}.npz"))
    X, y = d["X"], d["y"]
    t0 = time.perf_counter()
    pred = module.predict(model, X.copy())
    elapsed = time.perf_counter() - t0

    pred = np.asarray(pred)
    problems = []
    if pred.shape != (X.shape[0],):
        problems.append(f"shape {pred.shape} (기대 ({X.shape[0]},))")
    if not np.issubdtype(pred.dtype, np.integer):
        problems.append(f"dtype {pred.dtype} (정수형 아님)")
    if pred.size and (pred.min() < 0 or pred.max() > K - 1):
        problems.append(f"값 범위 {pred.min()}..{pred.max()} (기대 0..{K-1})")
    if elapsed > TIME_LIMIT:
        problems.append(f"시간 {elapsed:.1f}s > {TIME_LIMIT:.0f}s")

    ari = adjusted_rand_index(y, pred)
    counts = np.bincount(pred.astype(np.int64).clip(0), minlength=K)
    return {"name": name, "ari": ari, "score": score(ari), "time": elapsed,
            "counts": counts, "problems": problems}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sub_dir", nargs="?")
    p.add_argument("--train", action="store_true", help="train 점수도 출력")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.sub_dir:
        p.error("제출 폴더를 지정하세요")

    sub_dir = os.path.abspath(args.sub_dir)
    imports, bad = check_imports(os.path.join(sub_dir, "submission.py"))
    print(f"제출 폴더: {sub_dir}")
    print(f"import: {imports}" + (f"  ⚠ 허용 목록 밖: {bad}" if bad else "  (OK)"))

    module, model = load_submission(sub_dir)
    names = (["train"] if args.train else []) + ["dev_near", "dev_far"]
    results = {}
    for name in names:
        r = run_one(module, model, name)
        results[name] = r
        flag = "  ⚠ " + "; ".join(r["problems"]) if r["problems"] else ""
        print(f"  {name:9s} ARI={r['ari']:.4f}  점수={r['score']:5.1f}  "
              f"시간={r['time']:.3f}s  예측 군집 크기={r['counts'].tolist()}{flag}")

    final = float(np.floor((results["dev_near"]["score"] + results["dev_far"]["score"]) / 2 * 10 + 0.5) / 10)
    print(f"최종(dev) = (near {results['dev_near']['score']:.1f} + far {results['dev_far']['score']:.1f}) / 2 = {final:.1f}")


if __name__ == "__main__":
    main()
