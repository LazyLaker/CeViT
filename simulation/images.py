# Generate paired 81 by 81 grayscale images, Gaussian signals, latent noise and response labels.
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

G = np.array(
    [
        [1.0, 0.55, 0.25, 0.15],
        [0.55, 1.0, 0.15, 0.25],
        [0.25, 0.15, 1.0, 0.8],
        [0.15, 0.25, 0.8, 1.0],
    ]
)


def design():
    return (G.copy(), None)


aR = 0.84162123357


def makeR(S, z):
    return np.clip(np.rint((aR * S + z) / np.sqrt(1 + aR * aR) * 16.0), -40, 40) / 16.0


R_WEIGHT = 0.55
(B8, B2) = (2.7, 0.7)
(A8, A2) = (0.72, 0.54)
(ALIGN, F8, F2, FADE) = (0.75, 0.27, 0.32, 0.08)
arms = {"main": (B8, 4, None, None, None)}


def discord(a, b):
    from scipy.integrate import quad

    rho = G[2, 3]
    return (
        ndtr(a)
        + ndtr(b)
        - 2
        * quad(
            lambda z: (
                np.exp(-z * z / 2)
                / np.sqrt(2 * np.pi)
                * ndtr((b - rho * z) / np.sqrt(1 - rho * rho))
            ),
            -np.inf,
            a,
            epsabs=1e-12,
        )[0]
    )


def mixture():
    a = B8 + B2 + 2.6
    levels = [(B8 + B2, ALIGN), (B8 - B2, 1 - ALIGN)]
    d0 = d1 = 0.0
    for t, p in levels:
        for v, prob in ((t, 1 - FADE), (B8, FADE)):
            d0 += p * prob * discord(t, v)
            d1 += (
                p
                * prob
                * sum((discord(t + h, v + k) for (h, k) in [(a, 0), (-a, 0), (0, a), (0, -a)]))
                / 4
            )
    w = (0.15 - d0) / (d1 - d0)
    assert 0 < w < 1
    return (w, d0, d1)


def qvector(S, S2, T, T2, R, D):
    return np.c_[
        R_WEIGHT * R + 3 * D + A8 * T + A2 * T2 + 0.3 * S[:, None],
        B8 * S[:, None] + B2 * S2 + (B8 + B2 + 2.6) * D,
    ]


def latent(rep, n=15000):
    rng = np.random.default_rng(670000 + rep)
    (w, d0, d1) = mixture()
    (S, h, l) = rng.choice([-1, 1], size=(3, n))
    T = np.c_[h, h * np.where(rng.random(n) < F8, -1, 1)]
    T2 = np.c_[l, l * np.where(rng.random(n) < F2, -1, 1)]
    normal = np.ones((n, 2), int)
    normal[np.arange(n), rng.integers(2, size=n)] = rng.random(n) >= FADE
    R = makeR(S, rng.standard_normal(n))[:, None] * normal
    S2 = (S * np.where(rng.random(n) < ALIGN, 1, -1))[:, None] * normal
    D = np.zeros((n, 2))
    D[np.arange(n), rng.integers(2, size=n)] = rng.choice([-1, 1], size=n) * (rng.random(n) < w)
    q = qvector(S, S2, T, T2, R, D)
    u = np.random.default_rng(760000 + rep).standard_normal((n, 4)) @ np.linalg.cholesky(G).T
    out = q + u
    out[:, 2:] = out[:, 2:] > 0
    order = np.random.default_rng(850000 + rep).permutation(n)
    (tr, va, te) = np.split(order, [int(n * 0.6), int(n * 0.8)])
    return dict(
        q=q,
        y=out,
        u=u,
        G=G,
        train=tr,
        val=va,
        test=te,
        S=S,
        T=T,
        R=R,
        D=D,
        S2=S2,
        T2=T2,
        normal=normal,
    )


(y, x) = np.mgrid[-40:41, -40:41].astype("f")
r = np.hypot(x, y)
theta = np.arctan2(y, x)


def ramp(a):
    return 0.5 + 0.5 * np.cos(np.pi * np.clip(a, 0, 1))


disc = np.hypot(x + 10, y)
fovea = np.hypot(x - 9, y)
eye = ramp((r - 34) / 6)
md = disc <= 3.5
mf = fovea <= 3.5
wd = ramp((disc - 3.5) / 4.8)
wf = ramp((fovea - 3.5) / 5.6)
base = (137 - 0.022 * r * r + 29 * wd - 17 * wf).astype("f")


def pairs(radius):
    phi = (np.arange(48) + 0.5) * 2 * np.pi / 48
    xx = np.rint(radius * np.cos(phi)).astype(int) + 40
    yy = np.rint(radius * np.sin(phi)).astype(int) + 40
    dx = np.where(abs(np.sin(phi)) >= abs(np.cos(phi)), -np.sign(np.sin(phi)), 0).astype(int)
    dy = np.where(dx == 0, np.sign(np.cos(phi)), 0).astype(int)
    return np.stack([yy * 81 + xx, (yy + dy) * 81 + xx + dx])


fine = np.array([[pairs(19), pairs(23)], [pairs(29), pairs(33)]])
assert len(np.unique(fine)) == fine.size
mfree = np.ones(81 * 81, bool)
mfree[fine.ravel()] = False
mfree = mfree.reshape(81, 81)
regions = []
templates = []
for rad in [21, 31]:
    a = abs(r - rad)
    b = ramp((a - 2.1) / 3.3)
    h = (a <= 1.7) & mfree
    j = abs(y) < 0.45 * abs(x)
    k = abs(x) < 0.45 * abs(y)
    regions.append([(h & j & (x > 0), h & j & (x < 0)), (h & k & (y > 0), h & k & (y < 0))])
    templates.append([b * np.cos(theta), b * np.sin(theta)])


def grad(X, m):
    return (X[..., m[0]].mean(-1) - X[..., m[1]].mean(-1)) * 0.5


def quartic(d):
    d2 = np.square(d.astype("d"))
    z = d2[..., :24] - d2[..., 24:]
    return (z[..., 0, :] * z[..., 1, :]).sum(-1)


def components(X, K=4):
    assert K == 4
    R = np.rint((X[..., md].mean(-1) - 166) / 1.625) / 16.0
    D = np.rint((X[..., mf].mean(-1) - 120) / 57)
    vals = []
    for j in range(2):
        (a, b) = (grad(X, m) for m in regions[j])
        low = np.where(np.minimum(abs(a), abs(b)) < 7, 0, np.sign(a * b))
        v = X.reshape(X.shape[:-2] + (-1,))[..., fine[j]]
        high = np.sign(quartic(v[..., 0, :] - v[..., 1, :]))
        vals.append((low, high))
    return (vals[0][1], vals[1][1], R, D, vals[0][0], vals[1][0])


def qfun(X, b=B8, K=4):
    (S, T, R, D, S2, T2) = components(X, K)
    return np.stack(
        [R_WEIGHT * R + 3 * D + A8 * T + A2 * T2 + 0.3 * S, b * S + B2 * S2 + (b + B2 + 2.6) * D],
        -1,
    )


def vessels():
    g = np.random.default_rng(199340)
    bank = []
    for _ in range(80):
        z = np.zeros_like(x)
        for side in [-1, 1]:
            for k in range(3):
                slope = g.uniform(0.4, 0.85) + k * 0.76
                span = 16 + g.uniform(0, 11)
                t = x + 10
                arc = side * (slope * t - 0.013 * t * t + g.uniform(-2, 2) * np.sin(t / 7))
                width = g.uniform(0.46, 0.92)
                z += (
                    g.uniform(17, 31)
                    * np.exp(-0.5 * ((y - arc) / width) ** 2)
                    * ramp((abs(t) - span) / 9)
                )
                branch = arc + side * (t - 10) * (k - 1.5) * 0.36
                z += 14 * np.exp(-0.5 * ((y - branch) / 0.53) ** 2) * np.clip((t - 10) / 3, 0, 1)
        bank.append(z * (1 - wd))
    return np.asarray(bank, dtype="f")


def render(rep, data, count=None):
    n = len(data["S"]) if count is None else count
    rng = np.random.default_rng(870000 + rep)
    vessel = vessels()
    images = np.empty((n, 2, 81, 81), "f")
    for start in range(0, n, 128):
        ids = slice(start, min(start + 128, n))
        N = len(data["S"][ids])

        def get(k):
            return data[k][ids]

        def normal(sh):
            return rng.standard_normal(sh, dtype="f")

        def two(a):
            return np.repeat(a[:, None], 2, axis=1)

        smooth = gaussian_filter(normal((N, 1, 81, 81)), (0, 0, 2.4, 2.4)) * 52
        texture = normal((N, 2, 81, 81)) * 4.7
        shadow = vessel[rng.integers(len(vessel), size=(N, 1))]
        z = base + smooth + texture - shadow + normal((N, 2, 1, 1)) * 2
        for m, weight, target in [(md, wd, 166 + 26 * get("R")), (mf, wf, 120 + 57 * get("D"))]:
            z += weight * (target - z[..., m].mean(-1))[..., None, None]
        for j, low in enumerate([get("S2"), get("T2")]):
            a = two(rng.choice([-1, 1], N))
            for k, sign in enumerate([a * abs(low), a * low]):
                t = templates[j][k]
                m = regions[j][k]
                goal = sign * rng.uniform(14, 22, size=(N, 2))
                z += t * ((goal - grad(z, m)) / grad(t, m))[..., None, None]
        z = np.clip(z * eye, 0, 255)
        flat = z.reshape(N, 2, -1)
        for j, high in enumerate([two(get("S")), get("T")]):
            (p, q) = (fine[j][:, 0, :], fine[j][:, 1, :])
            avg = ((flat[..., p] + flat[..., q]) * 0.5).clip(22, 233)
            diff = (normal(avg.shape) * 5.2).clip(-19, 19)
            flip = np.sign(quartic(diff)) != high
            diff[..., 1, :] = np.where(
                flip[..., None], np.roll(diff[..., 1, :], 24, axis=-1), diff[..., 1, :]
            )
            flat[..., p] = avg + diff
            flat[..., q] = avg - diff
            mismatch = np.sign(quartic(flat[..., p] - flat[..., q])) != high
            if mismatch.any():
                for i, l in np.argwhere(mismatch):
                    for a in (p[1], q[1]):
                        flat[i, l, a] = np.roll(flat[i, l, a], 24)
        images[ids] = z
        np.testing.assert_allclose(qfun(z).transpose(0, 2, 1).reshape(-1, 4), get("q"), atol=1e-06)
    return images


def generate(arm, rep, n=15000):
    assert arm == "main"
    d = Path(f"rep{rep:02d}")
    d.mkdir(exist_ok=True)
    assert not (d / "cohort.npz").exists()
    data = latent(rep, n)
    X = render(rep, data)
    np.savez(d / "cohort.npz", X=X, **data)
    (w, d0, d1) = mixture()
    (S, R, D, T2, T, out, low) = [data[k] for k in ("S", "R", "D", "T2", "T", "y", "S2")]
    same = np.all(D == 0, 1)
    match = out[:, 2] == out[:, 3]
    info = dict(
        version="texture_v1",
        rep=rep,
        arm=arm,
        b=B8,
        a=B8 + B2 + 2.6,
        K=4,
        fade=FADE,
        w=w,
        expected_d0=d0,
        expected_d1=d1,
        r_S2S8=np.corrcoef(low.ravel(), np.repeat(S, 2))[0, 1],
        r_T2=np.corrcoef(T2.T)[0, 1],
        contrast_r_sample=np.corrcoef(T.T)[0, 1],
        r_sign=float(((S[:, None] * R > 0) + 0.5 * (R == 0)).mean()),
        concordance=match.mean(),
        agreement_equal=match[same].mean(),
        agreement_shift=match[~same].mean(),
        prevalence=out[:, 2:].mean(0).tolist(),
        q_corr=np.corrcoef(data["q"].T).tolist(),
        gamma0=G.tolist(),
    )
    (d / "design.json").write_text(json.dumps(info, indent=1))
    print(arm, rep, w, match.mean(), match[same].mean(), flush=True)
