"""
My sequence-model layers for Course 5, NumPy only.
Sequences are batched as (N, T, D). Every layer keeps parameters in .params and gradients in .grads.
Padding: an optional mask (N, T) of 1/0; at a padded step an RNN/LSTM just carries its state forward.
"""
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


class Layer:
    def __init__(self):
        self.params, self.grads = {}, {}


class Embedding(Layer):
    def __init__(self, vocab, dim, seed=0, init=None):
        super().__init__()
        r = np.random.default_rng(seed)
        self.params["E"] = init.copy() if init is not None else r.standard_normal((vocab, dim)) * 0.1

    def forward(self, ids):
        self.ids = ids
        return self.params["E"][ids]

    def backward(self, dout):
        g = np.zeros_like(self.params["E"])
        np.add.at(g, self.ids, dout)
        self.grads["E"] = g


class Linear(Layer):
    """Applied to the last axis, so it works on (N, D) and (N, T, D)."""
    def __init__(self, n_in, n_out, seed=0):
        super().__init__()
        r = np.random.default_rng(seed)
        self.params["W"] = r.standard_normal((n_in, n_out)) * np.sqrt(1.0 / n_in)
        self.params["b"] = np.zeros(n_out)

    def forward(self, x):
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dout):
        x2, d2 = self.x.reshape(-1, self.x.shape[-1]), dout.reshape(-1, dout.shape[-1])
        self.grads["W"] = x2.T @ d2
        self.grads["b"] = d2.sum(0)
        return dout @ self.params["W"].T


class RNN(Layer):
    """Vanilla tanh RNN: h_t = tanh(x_t Wx + h_{t-1} Wh + b)."""
    def __init__(self, n_in, n_hid, seed=0, reverse=False):
        super().__init__()
        r = np.random.default_rng(seed)
        self.H, self.reverse = n_hid, reverse
        self.params["Wx"] = r.standard_normal((n_in, n_hid)) * np.sqrt(1.0 / n_in)
        self.params["Wh"] = r.standard_normal((n_hid, n_hid)) * np.sqrt(1.0 / n_hid)
        self.params["b"] = np.zeros(n_hid)

    def forward(self, x, mask=None, h0=None):
        N, T, D = x.shape; H = self.H
        mask = np.ones((N, T)) if mask is None else mask
        order = range(T - 1, -1, -1) if self.reverse else range(T)
        h = np.zeros((N, H)) if h0 is None else h0
        out = np.zeros((N, T, H)); self.cache = []
        for t in order:
            hn = np.tanh(x[:, t] @ self.params["Wx"] + h @ self.params["Wh"] + self.params["b"])
            m = mask[:, t:t + 1]
            hn2 = m * hn + (1 - m) * h
            self.cache.append((x[:, t], h, hn, m, t)); h = hn2; out[:, t] = h
        self.h_last = h; self.xshape = x.shape
        return out

    def backward(self, dout, dh_last=None):
        N, T, D = self.xshape
        dx = np.zeros((N, T, D)); dh = np.zeros((N, self.H)) if dh_last is None else dh_last.copy()
        for k in ("Wx", "Wh", "b"): self.grads[k] = np.zeros_like(self.params[k])
        for (xt, hp, hn, m, t) in reversed(self.cache):
            dh = dh + dout[:, t]
            dhn = dh * m; dprev = dh * (1 - m)
            da = dhn * (1 - hn ** 2)
            self.grads["Wx"] += xt.T @ da; self.grads["Wh"] += hp.T @ da; self.grads["b"] += da.sum(0)
            dx[:, t] = da @ self.params["Wx"].T
            dh = da @ self.params["Wh"].T + dprev
        self.dh0 = dh
        return dx


class LSTM(Layer):
    """LSTM with gates ordered input, forget, candidate, output. Forget-gate bias starts at 1."""
    def __init__(self, n_in, n_hid, seed=0, reverse=False):
        super().__init__()
        r = np.random.default_rng(seed)
        H = n_hid; self.H, self.reverse = H, reverse
        self.params["Wx"] = r.standard_normal((n_in, 4 * H)) * np.sqrt(1.0 / n_in)
        self.params["Wh"] = r.standard_normal((H, 4 * H)) * np.sqrt(1.0 / H)
        b = np.zeros(4 * H); b[H:2 * H] = 1.0
        self.params["b"] = b

    def forward(self, x, mask=None, h0=None, c0=None):
        N, T, D = x.shape; H = self.H
        mask = np.ones((N, T)) if mask is None else mask
        order = range(T - 1, -1, -1) if self.reverse else range(T)
        h = np.zeros((N, H)) if h0 is None else h0
        c = np.zeros((N, H)) if c0 is None else c0
        out = np.zeros((N, T, H)); self.cache = []
        for t in order:
            a = x[:, t] @ self.params["Wx"] + h @ self.params["Wh"] + self.params["b"]
            i, f, g, o = sigmoid(a[:, :H]), sigmoid(a[:, H:2 * H]), np.tanh(a[:, 2 * H:3 * H]), sigmoid(a[:, 3 * H:])
            cn = f * c + i * g; tc = np.tanh(cn); hn = o * tc
            m = mask[:, t:t + 1]
            self.cache.append((x[:, t], h, c, i, f, g, o, cn, tc, m, t))
            h, c = m * hn + (1 - m) * h, m * cn + (1 - m) * c
            out[:, t] = h
        self.h_last, self.c_last, self.xshape = h, c, x.shape
        return out

    def backward(self, dout, dh_last=None, dc_last=None):
        N, T, D = self.xshape; H = self.H
        dx = np.zeros((N, T, D))
        dh = np.zeros((N, H)) if dh_last is None else dh_last.copy()
        dc = np.zeros((N, H)) if dc_last is None else dc_last.copy()
        for k in ("Wx", "Wh", "b"): self.grads[k] = np.zeros_like(self.params[k])
        for (xt, hp, cp, i, f, g, o, cn, tc, m, t) in reversed(self.cache):
            dh = dh + dout[:, t]
            dhn, dcn_in = dh * m, dc * m
            dprev_h, dprev_c = dh * (1 - m), dc * (1 - m)
            do = dhn * tc
            dcn = dcn_in + dhn * o * (1 - tc ** 2)
            di, df, dg = dcn * g, dcn * cp, dcn * i
            da = np.concatenate([di * i * (1 - i), df * f * (1 - f), dg * (1 - g ** 2), do * o * (1 - o)], axis=1)
            self.grads["Wx"] += xt.T @ da; self.grads["Wh"] += hp.T @ da; self.grads["b"] += da.sum(0)
            dx[:, t] = da @ self.params["Wx"].T
            dh = da @ self.params["Wh"].T + dprev_h
            dc = dcn * f + dprev_c
        self.dh0, self.dc0 = dh, dc
        return dx


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def cross_entropy(logits, targets, mask=None):
    """logits (..., V), targets (...) ints, mask (...) 1/0. Mean over unmasked positions; returns loss, dlogits."""
    p = softmax(logits)
    flat_p = p.reshape(-1, p.shape[-1]); tg = targets.reshape(-1)
    mk = np.ones(len(tg)) if mask is None else mask.reshape(-1).astype(float)
    n = max(mk.sum(), 1)
    loss = -np.sum(mk * np.log(flat_p[np.arange(len(tg)), tg] + 1e-12)) / n
    g = flat_p.copy(); g[np.arange(len(tg)), tg] -= 1
    g *= (mk / n)[:, None]
    return float(loss), g.reshape(p.shape)


def clip_grads(layers, limit):
    for l in layers:
        for k in l.grads: np.clip(l.grads[k], -limit, limit, out=l.grads[k])


class Adam:
    def __init__(self, layers, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.layers, self.lr, self.b1, self.b2, self.eps, self.t = layers, lr, b1, b2, eps, 0
        self.v = [{k: np.zeros_like(a) for k, a in l.params.items()} for l in layers]
        self.s = [{k: np.zeros_like(a) for k, a in l.params.items()} for l in layers]

    def step(self):
        self.t += 1
        for l, v, s in zip(self.layers, self.v, self.s):
            for k in l.params:
                g = l.grads[k]
                v[k] = self.b1 * v[k] + (1 - self.b1) * g
                s[k] = self.b2 * s[k] + (1 - self.b2) * g * g
                l.params[k] -= self.lr * (v[k] / (1 - self.b1 ** self.t)) / (np.sqrt(s[k] / (1 - self.b2 ** self.t)) + self.eps)


def gradient_check(layers, run, n=5, eps=1e-6, seed=0):
    """run(do_backward) -> loss; with do_backward=True it must also fill every layer's .grads.
    Returns the worst relative difference per parameter array."""
    rng = np.random.default_rng(seed)
    run(True)
    res = {}
    for li, l in enumerate(layers):
        for k, a in l.params.items():
            worst = 0.0
            ana_all = l.grads[k].copy()
            for _ in range(n):
                idx = tuple(rng.integers(0, s) for s in a.shape)
                old = a[idx]
                a[idx] = old + eps; lp = run(False)
                a[idx] = old - eps; lm = run(False)
                a[idx] = old
                num, ana = (lp - lm) / (2 * eps), ana_all[idx]
                worst = max(worst, abs(num - ana) / (abs(num) + abs(ana) + 1e-10))
            res[f"{li}:{type(l).__name__}.{k}"] = worst
    return res
