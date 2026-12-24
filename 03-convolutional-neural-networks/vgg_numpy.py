"""
Pretrained VGG16 / VGG19 (ImageNet weights from the Keras release, no top layers), run with NumPy only.
h5py is used only to read the weight file. Images go in as (N, H, W, 3) RGB in 0..255.
"""
import sys, os
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/..")
import data_utils, h5py

URL = "https://github.com/fchollet/deep-learning-models/releases/download/v0.1/{}_weights_tf_dim_ordering_tf_kernels_notop.h5"
PLAN = {
    "vgg16": [("block1", 2), ("block2", 2), ("block3", 3), ("block4", 3), ("block5", 3)],
    "vgg19": [("block1", 2), ("block2", 2), ("block3", 4), ("block4", 4), ("block5", 4)],
}
MEAN_BGR = np.array([103.939, 116.779, 123.68], dtype=np.float32)


def load_weights(name="vgg16"):
    path = data_utils.download(URL.format(name), f"{name}_notop.h5")
    w = {}
    with h5py.File(path, "r") as f:
        for blk, n in PLAN[name]:
            for i in range(1, n + 1):
                layer = f"{blk}_conv{i}"
                g = f[layer]
                w[layer] = (np.array(g[f"{layer}_W_1:0"], dtype=np.float32), np.array(g[f"{layer}_b_1:0"], dtype=np.float32))
    return w


def conv3x3_relu(x, W, b):
    """x (N,H,W,C) float32, same padding."""
    N, H, Wd, C = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    win = sliding_window_view(xp, (3, 3), axis=(1, 2))              # (N,H,W,C,3,3)
    cols = win.transpose(0, 1, 2, 4, 5, 3).reshape(N * H * Wd, 9 * C)
    out = cols @ W.reshape(9 * C, -1) + b
    return np.maximum(out, 0).reshape(N, H, Wd, -1)


def maxpool2(x):
    N, H, W, C = x.shape
    return x[:, :H // 2 * 2, :W // 2 * 2].reshape(N, H // 2, 2, W // 2, 2, C).max(axis=(2, 4))


def preprocess(x):
    return (x[..., ::-1].astype(np.float32) - MEAN_BGR)             # RGB -> BGR, subtract the ImageNet mean


def forward(x, weights, name="vgg16", keep=()):
    """Run the conv stack. Returns the final pooled map and a dict of the layers named in `keep`."""
    kept = {}
    x = preprocess(x)
    for blk, n in PLAN[name]:
        for i in range(1, n + 1):
            x = conv3x3_relu(x, *weights[f"{blk}_conv{i}"])
            if f"{blk}_conv{i}" in keep: kept[f"{blk}_conv{i}"] = x
        x = maxpool2(x)
        if f"{blk}_pool" in keep: kept[f"{blk}_pool"] = x
    return x, kept


class StyleNet:
    """VGG with average pooling, truncated after layer `upto`, that can also run backwards to the input image.
    Used for neural style transfer: forward(x) gives the activations, backward({layer: gradient}) gives the gradient on x.
    x is (1, H, W, 3) already in the VGG input space (BGR, mean subtracted)."""
    def __init__(self, weights, name="vgg19", upto="block4_conv2"):
        self.w, self.ops = weights, []
        for blk, n in PLAN[name]:
            for i in range(1, n + 1):
                self.ops.append(("conv", f"{blk}_conv{i}")); self.ops.append(("relu", f"{blk}_conv{i}"))
                if f"{blk}_conv{i}" == upto: return
            self.ops.append(("pool", f"{blk}_pool"))

    def forward(self, x):
        self.cache, acts = [], {}
        for kind, nm in self.ops:
            if kind == "conv":
                W, b = self.w[nm]; N, H, Wd, C = x.shape
                xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
                cols = sliding_window_view(xp, (3, 3), axis=(1, 2)).transpose(0, 1, 2, 4, 5, 3).reshape(N * H * Wd, 9 * C)
                self.cache.append(cols); x = (cols @ W.reshape(9 * C, -1) + b).reshape(N, H, Wd, -1)
            elif kind == "relu":
                self.cache.append(x > 0); x = np.maximum(x, 0); acts[nm] = x
            else:
                N, H, Wd, C = x.shape; self.cache.append(x.shape)
                x = x[:, :H // 2 * 2, :Wd // 2 * 2].reshape(N, H // 2, 2, Wd // 2, 2, C).mean(axis=(2, 4))
        return acts

    def backward(self, grads):
        g = 0
        for (kind, nm), c in zip(reversed(self.ops), reversed(self.cache)):
            if kind == "relu":
                if nm in grads: g = g + grads[nm]
                g = g * c
            elif kind == "conv":
                W, _ = self.w[nm]; N, H, Wd, Cout = g.shape; C = W.shape[2]
                dcols = (g.reshape(-1, Cout) @ W.reshape(9 * C, Cout).T).reshape(N, H, Wd, 3, 3, C)
                dxp = np.zeros((N, H + 2, Wd + 2, C), np.float32)
                for i in range(3):
                    for j in range(3): dxp[:, i:i + H, j:j + Wd] += dcols[:, :, :, i, j]
                g = dxp[:, 1:-1, 1:-1]
            else:
                N, H, Wd, C = c
                up = np.repeat(np.repeat(g, 2, axis=1), 2, axis=2) / 4
                full = np.zeros((N, H, Wd, C), np.float32); full[:, :up.shape[1], :up.shape[2]] = up; g = full
        return g
