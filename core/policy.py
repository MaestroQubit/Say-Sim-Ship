"""Our own tiny neural network, written with plain numpy (no PyTorch needed).

It runs on a laptop, a Raspberry Pi, or anything that has Python + numpy.
"""

import numpy as np

from core import config as C


class Policy:
    def __init__(self, sizes=None, seed=0):
        self.sizes = list(sizes or [C.OBS_SIZE, *C.HIDDEN, C.ACT_SIZE])
        if len(self.sizes) < 2 or any(
            not isinstance(size, (int, np.integer)) or size <= 0
            for size in self.sizes
        ):
            raise ValueError("Policy layer sizes must be positive integers.")
        rng = np.random.default_rng(seed)
        self.shapes = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            self.shapes += [(a, b), (b,)]
        params = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            params.append(rng.normal(0, 1 / np.sqrt(a), (a, b)).ravel())
            params.append(np.zeros(b))
        self.theta = np.concatenate(params).astype(np.float32)

    @property
    def num_params(self):
        return self.theta.size

    def _unflatten(self, theta):
        theta = np.asarray(theta)
        if theta.ndim != 1 or theta.size != self.num_params:
            raise ValueError(f"Policy parameters must have shape ({self.num_params},).")
        out, i = [], 0
        for s in self.shapes:
            n = int(np.prod(s))
            out.append(theta[i : i + n].reshape(s))
            i += n
        return out

    def act(self, obs, theta=None):
        """obs (N, OBS_SIZE) -> actions (N, 2) in [-1, 1]."""
        obs = np.asarray(obs)
        if obs.ndim != 2 or obs.shape[1] != self.sizes[0]:
            raise ValueError(
                f"Observations must have shape (N, {self.sizes[0]})."
            )
        layers = self._unflatten(self.theta if theta is None else theta)
        h = obs
        for k in range(0, len(layers), 2):
            h = np.tanh(h @ layers[k] + layers[k + 1])
        return h

    def act_population(self, obs, thetas):
        """Many different networks at once.
        obs (P, K, OBS) and thetas (P, D) -> (P, K, 2)."""
        obs = np.asarray(obs)
        thetas = np.asarray(thetas)
        if obs.ndim != 3 or obs.shape[2] != self.sizes[0]:
            raise ValueError(
                f"Population observations must have shape (P, K, {self.sizes[0]})."
            )
        if thetas.ndim != 2 or thetas.shape != (obs.shape[0], self.num_params):
            raise ValueError(
                f"Population parameters must have shape (P, {self.num_params})."
            )
        i, h = 0, obs
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            W = thetas[:, i : i + a * b].reshape(-1, a, b)
            i += a * b
            bias = thetas[:, i : i + b]
            i += b
            h = np.tanh(np.einsum("pka,pab->pkb", h, W) + bias[:, None, :])
        return h

    def save(self, path, **meta):
        np.savez(path, theta=self.theta, sizes=np.array(self.sizes), **meta)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            sizes = [int(s) for s in d["sizes"]]
            theta = np.asarray(d["theta"], dtype=np.float32)
        p = cls(sizes=sizes)
        if p.sizes[0] != C.OBS_SIZE or p.sizes[-1] != C.ACT_SIZE:
            raise ValueError("Policy model dimensions do not match this project.")
        if theta.shape != (p.num_params,) or not np.isfinite(theta).all():
            raise ValueError("Policy model parameters have an invalid shape or value.")
        p.theta = theta
        return p
