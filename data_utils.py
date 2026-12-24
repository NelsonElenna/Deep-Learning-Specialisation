"""
Small helpers to fetch the public datasets I use (nothing is stored in the repo).
Everything is downloaded the first time it is needed and cached in data/cache/ (ignored by git).
Only the standard library and NumPy are used here (PIL / h5py only decode image / weight files elsewhere).
"""
import gzip, io, os, struct, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "cache")


def download(url, name=None):
    """Download url into data/cache/ once and return the local path."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name or url.split("/")[-1])
    if not os.path.exists(path):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        last = None
        for _ in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f:
                    f.write(r.read())
                os.replace(path + ".part", path)
                break
            except Exception as e:          # retry a couple of times
                last = e
        else:
            raise last
    return path


def _idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic, = struct.unpack(">I", data[:4])
    ndim = magic & 0xFF
    dims = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist():
    """Handwritten digits (LeCun et al.), 60000 train + 10000 test, 28x28, mirror on GitHub (fgnt/mnist)."""
    b = "https://raw.githubusercontent.com/fgnt/mnist/master/"
    f = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]
    xtr, ytr, xte, yte = [_idx(download(b + n)) for n in f]
    return xtr, ytr, xte, yte


FASHION_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def load_fashion_mnist():
    """Zalando article images (Xiao et al., 2017), 60000 train + 10000 test, 28x28."""
    b = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
    f = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]
    xtr, ytr, xte, yte = [_idx(download(b + n, "fashion-" + n)) for n in f]
    return xtr, ytr, xte, yte


def load_csv(url, name=None, delimiter=",", skip_header=0):
    return np.genfromtxt(download(url, name), delimiter=delimiter, skip_header=skip_header, dtype=None, encoding="utf-8")
