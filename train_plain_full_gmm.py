"""Train the final plain Full GMM using Train X only.
Extracted/adapted from Challenge2_강의범위_재현.zip/src/models.py.
AI assistance: OpenAI Codex (original), ChatGPT (standalone extraction).
Usage: python train_plain_full_gmm.py train.npz --output model.pkl
Also accepts train_X.npy. No train labels or Dev data are loaded.
"""
import os
for _env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_env] = "1"
import argparse
import pickle
from pathlib import Path
import numpy as np

K = 5
EM_STOPS = ((6, 1e-5),)
SEED = 32049
RIDGE = 1e-5
COLUMNS = list(range(6))


class Design:
    """Cache powers for the standard Gaussian log likelihood and weighted moments."""

    def __init__(self, x):
        self.x = np.ascontiguousarray(x, dtype=np.float64)
        self.dim = self.x.shape[1]
        self.left, self.right = np.triu_indices(self.dim)
        self.cross = np.where(self.left == self.right, 1., 2.)
        self.basis = np.column_stack((np.ones(len(x)), x, x[:, self.left] * x[:, self.right]))
        self.eye = np.eye(self.dim)

    def moments(self, responsibility):
        sufficient = responsibility.T @ self.basis
        mass = sufficient[:, 0].copy()
        if not np.all(np.isfinite(mass)) or mass.min() < 1e-10:
            raise ValueError("a component has negligible effective mass")
        sufficient /= mass[:, None]
        means = sufficient[:, 1:1 + self.dim]
        second = np.empty((K, self.dim, self.dim))
        second[:, self.left, self.right] = sufficient[:, 1 + self.dim:]
        second[:, self.right, self.left] = sufficient[:, 1 + self.dim:]
        covariance = second - means[:, :, None] * means[:, None, :]
        return mass / len(self.x), means, covariance

def squared_distances(x, centers):
    norms = np.sum(x * x, axis=1)[:, None]
    distance = norms + np.sum(centers * centers, axis=1) - 2 * (x @ centers.T)
    return np.maximum(distance, 0.)

def beginning_centers(x, seed, plus):
    rng = np.random.default_rng(seed)
    if not plus:
        return x[rng.choice(len(x), K, replace=False)].copy()
    indices = [int(rng.integers(len(x)))]
    closest = squared_distances(x, x[indices])[:, 0]
    for _ in range(K - 1):
        closest[indices] = 0.
        total = closest.sum()
        if total <= 0.:
            raise ValueError("fewer than K distinct points for K-means++")
        indices.append(int(rng.choice(len(x), p=closest / total)))
        closest = np.minimum(closest, squared_distances(x, x[[indices[-1]]])[:, 0])
    return x[indices].copy()

def covariance_factor(covariance):
    lower = np.linalg.cholesky(covariance)
    inverse_lower = np.linalg.solve(lower, np.broadcast_to(np.eye(covariance.shape[-1]), lower.shape))
    precision = inverse_lower.transpose(0, 2, 1) @ inverse_lower
    logdet = 2 * np.log(np.diagonal(lower, axis1=-2, axis2=-1)).sum(axis=1)
    return precision, logdet

def gaussian_coefficients(design, means, precision, log_offsets):
    direction = (precision @ means[:, :, None])[:, :, 0]
    bias = log_offsets - .5 * np.sum(direction * means, axis=1)
    quadratic = -.5 * precision[:, design.left, design.right] * design.cross
    return np.column_stack((bias, direction, quadratic)).T

def e_step(design, weights, means, covariance):
    precision, logdet = covariance_factor(covariance)
    offset = np.log(weights) - .5 * logdet
    scores = design.basis @ gaussian_coefficients(design, means, precision, offset)
    peak = scores.max(axis=1, keepdims=True)
    exponential = np.exp(scores - peak)
    denom = exponential.sum(axis=1, keepdims=True)
    log_evidence = (peak + np.log(denom))[:, 0] - .5 * design.dim * np.log(2 * np.pi)
    return exponential / denom, float(log_evidence.mean()), precision, offset

def gmm_path(design, initial, ridge, stops=EM_STOPS):
    """Use one trajectory for all predeclared max-iteration and tolerance settings."""
    if isinstance(initial, tuple):
        try:
            r, last, _, _ = e_step(design, *initial)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            return [], list(stops), str(exc)
    else:
        r, last = initial, -np.inf
    pending = list(stops)
    checkpoints = []
    failure = ""
    for iteration in range(1, max(limit for limit, _ in stops) + 1):
        try:
            weights, means, covariance = design.moments(r)
            covariance += ridge * design.eye
            r, ll, precision, log_offsets = e_step(design, weights, means, covariance)
            if not np.isfinite(ll):
                raise ValueError("nonfinite likelihood")
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            failure = str(exc)
            break
        change = abs(ll - last)
        finished = [(cap, tol) for cap, tol in pending if iteration >= cap or change <= tol]
        if finished:
            checkpoints.append({
                "iteration": iteration, "loglik": ll, "change": change, "policies": finished,
                "means": means, "covariance": covariance, "weights": weights,
                "precision": precision, "log_offsets": log_offsets,
            })
            pending = [s for s in pending if s not in finished]
        if not pending:
            break
        last = ll
    return checkpoints, pending, failure


def train_model(train):
    """Reproduce the selected model, not the entire hyperparameter search."""
    train = np.asarray(train, dtype=np.float64)
    if train.ndim != 2 or train.shape[1] != 10 or len(train) < K:
        raise ValueError("Train X must have shape (N, 10), N >= 5")
    if not np.all(np.isfinite(train)):
        raise ValueError("Train X must contain only finite values")

    # 1. Select the six features fixed by the final recipe, then standardize.
    selected = train[:, COLUMNS]
    offset = selected.mean(axis=0)
    scale = np.maximum(selected.std(axis=0), 1e-12)
    design = Design((selected - offset) / scale)

    # 2. K-means++ chooses the five initial means (no K-means training).
    centers = beginning_centers(design.x, SEED, plus=True)
    weights = np.full(K, 1 / K)
    covariance = np.broadcast_to(design.eye, (K, design.dim, design.dim))

    # 3. Standard EM, at most 6 iterations; stop earlier at tolerance 1e-5.
    checkpoints, _, failure = gmm_path(design, (weights, centers, covariance), RIDGE, EM_STOPS)
    if failure or len(checkpoints) != 1:
        raise ValueError(f"GMM training failed: {failure}")
    fitted = checkpoints[0]

    # 4. Export the same fixed inference dictionary as the original rebuild.py.
    model = dict(columns=COLUMNS.copy(), offset=offset.tolist(), scale=scale.tolist(),
                 pca_axes=None, means=fitted["means"].tolist(),
                 precision=fitted["precision"].tolist(), log_offsets=fitted["log_offsets"].tolist())
    return model, fitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, help="Official train.npz or extracted train_X.npy")
    parser.add_argument("--output", type=Path, default=Path("model.pkl"))
    args = parser.parse_args()
    if args.train.suffix.lower() == ".npz":
        with np.load(args.train, allow_pickle=False) as data:
            train = data["X"]
    else:
        train = np.load(args.train, allow_pickle=False)
    model, fitted = train_model(train)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(pickle.dumps(model, protocol=4))
    print(f"Iterations: {fitted['iteration']}; mean log likelihood: {fitted['loglik']:.12f}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
