"""
Loader for the public COVID-19 chest X-ray image collection (Cohen et al., 2020).
Source: https://github.com/ieee8023/covid-chestxray-dataset

Run this file once (python chest_xray_data.py). It downloads the metadata and the
frontal (and side-view) chest X-rays from GitHub, shrinks each image to 128x128 greyscale and saves
everything to data/cache/cxr/. The images themselves are not stored in
this repo: each one has its own licence (mostly CC BY / CC BY-NC-SA), so please read
the dataset page before reusing them.
"""
import csv, io, os, sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen, Request

BASE = "https://raw.githubusercontent.com/ieee8023/covid-chestxray-dataset/master/"
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "cache", "cxr")
NPZ = os.path.join(CACHE, "cxr128.npz")
NPZ_LATERAL = os.path.join(CACHE, "cxr128_lateral.npz")
SIZE = 128
FRONTAL = {"PA", "AP", "AP Erect", "AP Supine"}


def _get(url, tries=3):
    for t in range(tries):
        try:
            return urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()
        except Exception as e:
            err = e
    raise err


def _label(finding):
    # 0 = COVID-19, 1 = other pneumonia, 2 = no finding, -1 = not used here
    if finding.startswith("Pneumonia/Viral/COVID-19"):
        return 0
    if finding.startswith("Pneumonia"):
        return 1
    if finding == "No Finding":
        return 2
    return -1


def _load_image(fname):
    from PIL import Image      # only used to decode jpg/png files
    raw = _get(BASE + "images/" + fname)
    im = Image.open(io.BytesIO(raw)).convert("L")
    im = im.resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def build(lateral=False):
    """lateral=False: frontal films with a usable label. lateral=True: the side-view (L) films."""
    os.makedirs(CACHE, exist_ok=True)
    meta = _get(BASE + "metadata.csv").decode("utf-8", errors="ignore")
    if lateral:
        rows = [r for r in csv.DictReader(io.StringIO(meta)) if r["modality"] == "X-ray" and r["view"] == "L"]
    else:
        rows = [r for r in csv.DictReader(io.StringIO(meta))
                if r["modality"] == "X-ray" and r["view"] in FRONTAL and _label(r["finding"]) >= 0]
    print(len(rows), "lateral" if lateral else "frontal", "X-rays selected, downloading ...")

    def work(r):
        try:
            return _load_image(r["filename"])
        except Exception as e:
            print("skipped", r["filename"], e)
            return None

    with ThreadPoolExecutor(8) as ex:
        imgs = list(ex.map(work, rows))
    keep = [(r, im) for r, im in zip(rows, imgs) if im is not None]
    np.savez_compressed(
        NPZ_LATERAL if lateral else NPZ,
        images=np.stack([im for _, im in keep]),
        label=np.array([_label(r["finding"]) for r, _ in keep]),
        patient=np.array([r["patientid"] for r, _ in keep]),
        view=np.array([r["view"] for r, _ in keep]),
        finding=np.array([r["finding"] for r, _ in keep]),
        filename=np.array([r["filename"] for r, _ in keep]),
        license=np.array([r["license"] for r, _ in keep]),
    )
    print("saved", len(keep), "images")


def load():
    """Returns a dict of arrays. Builds the cache on first use."""
    if not os.path.exists(NPZ):
        build()
    d = np.load(NPZ)
    return {k: d[k] for k in d.files}


def load_lateral():
    """The side-view films (used in the anomaly notebook as an obviously different kind of image)."""
    if not os.path.exists(NPZ_LATERAL):
        build(lateral=True)
    d = np.load(NPZ_LATERAL)
    return {k: d[k] for k in d.files}


if __name__ == "__main__":
    build()
    build(lateral=True)
