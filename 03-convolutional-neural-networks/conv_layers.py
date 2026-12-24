"""
My NumPy layers for Course 4. Images are (N, C, H, W). Every layer has forward(x, train) and backward(dout)
and keeps its parameters in self.params and their gradients in self.grads.
Convolution uses the im2col idea: every k x k patch becomes a row, so the convolution is one matrix product.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Layer:
    params, grads = None, None
    def forward(self, x, train=True): raise NotImplementedError
    def backward(self, dout): raise NotImplementedError
    def __init__(self):
        self.params, self.grads = {}, {}


class Conv2D(Layer):
    def __init__(self, in_c, out_c, k=3, stride=1, pad=0, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.k, self.s, self.p = k, stride, pad
        self.params["W"] = rng.standard_normal((out_c, in_c, k, k)) * np.sqrt(2.0 / (in_c * k * k))     # He
        self.params["b"] = np.zeros(out_c)

    def forward(self, x, train=True):
        N, C, H, W = x.shape
        k, s, p = self.k, self.s, self.p
        xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p))) if p else x
        win = sliding_window_view(xp, (k, k), axis=(2, 3))[:, :, ::s, ::s]          # (N, C, Ho, Wo, k, k)
        Ho, Wo = win.shape[2], win.shape[3]
        cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(N * Ho * Wo, C * k * k)
        Wm = self.params["W"].reshape(self.params["W"].shape[0], -1)
        out = cols @ Wm.T + self.params["b"]
        self.cache = (x.shape, cols, Ho, Wo)
        return out.reshape(N, Ho, Wo, -1).transpose(0, 3, 1, 2)

    def backward(self, dout):
        (N, C, H, W), cols, Ho, Wo = self.cache
        k, s, p = self.k, self.s, self.p
        out_c = self.params["W"].shape[0]
        d2 = dout.transpose(0, 2, 3, 1).reshape(-1, out_c)
        self.grads["W"] = (d2.T @ cols).reshape(self.params["W"].shape)
        self.grads["b"] = d2.sum(axis=0)
        dcols = (d2 @ self.params["W"].reshape(out_c, -1)).reshape(N, Ho, Wo, C, k, k)
        dxp = np.zeros((N, C, H + 2 * p, W + 2 * p))
        for i in range(k):
            for j in range(k):
                dxp[:, :, i:i + s * Ho:s, j:j + s * Wo:s] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
        return dxp[:, :, p:p + H, p:p + W] if p else dxp


class MaxPool(Layer):
    """Non-overlapping k x k max pooling (stride = k). Trailing rows/columns that do not fill a window are cut."""
    def __init__(self, k=2):
        super().__init__(); self.k = k

    def forward(self, x, train=True):
        N, C, H, W = x.shape; k = self.k
        Ho, Wo = H // k, W // k
        win = x[:, :, :Ho * k, :Wo * k].reshape(N, C, Ho, k, Wo, k).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, Ho, Wo, k * k)
        self.arg = win.argmax(axis=4)
        self.shape = x.shape
        return win.max(axis=4)

    def backward(self, dout):
        N, C, H, W = self.shape; k = self.k
        Ho, Wo = dout.shape[2], dout.shape[3]
        d = np.zeros((N, C, Ho, Wo, k * k))
        np.put_along_axis(d, self.arg[..., None], dout[..., None], axis=4)
        d = d.reshape(N, C, Ho, Wo, k, k).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, Ho * k, Wo * k)
        dx = np.zeros(self.shape)
        dx[:, :, :Ho * k, :Wo * k] = d
        return dx


class AvgPool(Layer):
    def __init__(self, k=2):
        super().__init__(); self.k = k

    def forward(self, x, train=True):
        N, C, H, W = x.shape; k = self.k
        Ho, Wo = H // k, W // k
        self.shape = x.shape
        return x[:, :, :Ho * k, :Wo * k].reshape(N, C, Ho, k, Wo, k).mean(axis=(3, 5))

    def backward(self, dout):
        N, C, H, W = self.shape; k = self.k
        Ho, Wo = dout.shape[2], dout.shape[3]
        d = np.repeat(np.repeat(dout, k, axis=2), k, axis=3) / (k * k)
        dx = np.zeros(self.shape); dx[:, :, :Ho * k, :Wo * k] = d
        return dx


class GlobalAvgPool(Layer):
    def forward(self, x, train=True):
        self.shape = x.shape
        return x.mean(axis=(2, 3))

    def backward(self, dout):
        N, C, H, W = self.shape
        return np.broadcast_to(dout[:, :, None, None] / (H * W), self.shape).copy()


class ReLU(Layer):
    def forward(self, x, train=True):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask


class Flatten(Layer):
    def forward(self, x, train=True):
        self.shape = x.shape
        return x.reshape(len(x), -1)

    def backward(self, dout):
        return dout.reshape(self.shape)


class Dense(Layer):
    def __init__(self, n_in, n_out, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.params["W"] = rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)
        self.params["b"] = np.zeros(n_out)

    def forward(self, x, train=True):
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dout):
        self.grads["W"] = self.x.T @ dout
        self.grads["b"] = dout.sum(axis=0)
        return dout @ self.params["W"].T


class Dropout(Layer):
    def __init__(self, keep=0.5, seed=0):
        super().__init__(); self.keep = keep; self.rng = np.random.default_rng(seed)

    def forward(self, x, train=True):
        if not train:
            return x
        self.mask = (self.rng.random(x.shape) < self.keep) / self.keep
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask


class BatchNorm2D(Layer):
    def __init__(self, c, momentum=0.9, eps=1e-5):
        super().__init__()
        self.params["gamma"], self.params["beta"] = np.ones(c), np.zeros(c)
        self.run_mean, self.run_var = np.zeros(c), np.ones(c)
        self.m, self.eps = momentum, eps

    def forward(self, x, train=True):
        if train:
            mu, var = x.mean(axis=(0, 2, 3)), x.var(axis=(0, 2, 3))
            self.run_mean = self.m * self.run_mean + (1 - self.m) * mu
            self.run_var = self.m * self.run_var + (1 - self.m) * var
        else:
            mu, var = self.run_mean, self.run_var
        self.xhat = (x - mu[None, :, None, None]) / np.sqrt(var[None, :, None, None] + self.eps)
        self.inv = 1 / np.sqrt(var + self.eps)
        return self.params["gamma"][None, :, None, None] * self.xhat + self.params["beta"][None, :, None, None]

    def backward(self, dout):
        N, C, H, W = dout.shape; M = N * H * W
        self.grads["gamma"] = (dout * self.xhat).sum(axis=(0, 2, 3))
        self.grads["beta"] = dout.sum(axis=(0, 2, 3))
        dxhat = dout * self.params["gamma"][None, :, None, None]
        return (self.inv[None, :, None, None] / M) * (M * dxhat - dxhat.sum(axis=(0, 2, 3), keepdims=True)
                                                       - self.xhat * (dxhat * self.xhat).sum(axis=(0, 2, 3), keepdims=True))


class Upsample2x(Layer):
    """Nearest-neighbour upsampling by 2 (each pixel becomes a 2 x 2 block)."""
    def forward(self, x, train=True):
        return np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)

    def backward(self, dout):
        N, C, H, W = dout.shape
        return dout.reshape(N, C, H // 2, 2, W // 2, 2).sum(axis=(3, 5))


class Sequential(Layer):
    def __init__(self, layers):
        super().__init__(); self.layers = layers

    def forward(self, x, train=True):
        for l in self.layers:
            x = l.forward(x, train)
        return x

    def backward(self, dout):
        for l in reversed(self.layers):
            dout = l.backward(dout)
        return dout

    def parametrised(self):
        out = []
        for l in self.layers:
            if isinstance(l, (Sequential, Residual)):
                out += l.parametrised()
            elif l.params:
                out.append(l)
        return out


class Residual(Layer):
    """y = main(x) + shortcut(x); the shortcut is the identity unless a layer (e.g. a 1x1 convolution) is given."""
    def __init__(self, main, shortcut=None):
        super().__init__(); self.main, self.shortcut = main, shortcut

    def forward(self, x, train=True):
        s = x if self.shortcut is None else self.shortcut.forward(x, train)
        return self.main.forward(x, train) + s

    def backward(self, dout):
        dm = self.main.backward(dout)
        ds = dout if self.shortcut is None else self.shortcut.backward(dout)
        return dm + ds

    def parametrised(self):
        out = self.main.parametrised()
        if self.shortcut is not None:
            out += self.shortcut.parametrised() if isinstance(self.shortcut, Sequential) else ([self.shortcut] if self.shortcut.params else [])
        return out


class Concat(Layer):
    """Joins two (N, C, H, W) tensors along channels (the U-Net skip connection). Use forward2 / backward2."""
    def forward2(self, a, b):
        self.ca = a.shape[1]
        return np.concatenate([a, b], axis=1)

    def backward2(self, dout):
        return dout[:, :self.ca], dout[:, self.ca:]


# ---------- losses ----------
def softmax_cross_entropy(logits, labels):
    """Mean cross-entropy of softmax(logits) for integer labels; returns loss and gradient wrt logits."""
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
    n = len(labels)
    loss = -np.mean(np.log(p[np.arange(n), labels] + 1e-12))
    g = p.copy(); g[np.arange(n), labels] -= 1
    return float(loss), g / n, p


def sigmoid_cross_entropy(logits, targets, weight=None):
    """Mean binary cross-entropy with logits (optionally per-element weights); returns loss and gradient."""
    p = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
    w = np.ones_like(p) if weight is None else weight
    loss = -np.sum(w * (targets * np.log(p + 1e-12) + (1 - targets) * np.log(1 - p + 1e-12))) / w.sum()
    return float(loss), w * (p - targets) / w.sum(), p


# ---------- Adam on any model that exposes parametrised() ----------
class Adam:
    def __init__(self, model, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, l2=0.0):
        self.layers = model.parametrised() if hasattr(model, "parametrised") else [l for l in model if l.params]
        self.lr, self.b1, self.b2, self.eps, self.l2, self.t = lr, b1, b2, eps, l2, 0
        self.v = [{k: np.zeros_like(a) for k, a in l.params.items()} for l in self.layers]
        self.s = [{k: np.zeros_like(a) for k, a in l.params.items()} for l in self.layers]

    def step(self):
        self.t += 1
        for l, v, s in zip(self.layers, self.v, self.s):
            for k in l.params:
                g = l.grads[k] + (self.l2 * l.params[k] if k == "W" else 0)
                v[k] = self.b1 * v[k] + (1 - self.b1) * g
                s[k] = self.b2 * s[k] + (1 - self.b2) * g * g
                l.params[k] -= self.lr * (v[k] / (1 - self.b1 ** self.t)) / (np.sqrt(s[k] / (1 - self.b2 ** self.t)) + self.eps)


# ---------- numerical gradient check for any Sequential ----------
def gradient_check(model, x, loss_fn, n=6, eps=1e-5, seed=0):
    """loss_fn(output) -> (loss, dout). Returns the worst relative difference per parameter array."""
    rng = np.random.default_rng(seed)
    out = model.forward(x, True)
    loss, dout = loss_fn(out)[:2]
    model.backward(dout)
    res = {}
    for li, l in enumerate(model.parametrised()):
        for k, a in l.params.items():
            worst = 0.0
            for _ in range(n):
                idx = tuple(rng.integers(0, s) for s in a.shape)
                old = a[idx]
                a[idx] = old + eps; lp = loss_fn(model.forward(x, True))[0]
                a[idx] = old - eps; lm = loss_fn(model.forward(x, True))[0]
                a[idx] = old
                num, ana = (lp - lm) / (2 * eps), l.grads[k][idx]
                worst = max(worst, abs(num - ana) / (abs(num) + abs(ana) + 1e-12))
            res[f"{li}:{type(l).__name__}.{k}"] = worst
    return res
