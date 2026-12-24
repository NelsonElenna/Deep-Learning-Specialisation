"""
Loaders for the real public data used in Course 4. Nothing is stored in this repo: the first call
clones or downloads what it needs into data/cache/ (git ignores that folder) and builds small cached arrays.

- lung / opacity segmentation: 100 chest X-rays with masks drawn by radiologists
  (GeneralBlockchain/covid-19-chest-xray-segmentations-dataset on GitHub; CC BY 4.0 repo, per-image licences in its metadata.csv)
- blood-cell detection: BCCD dataset, 364 microscope images with boxes for RBC / WBC / platelets
  (Shenggan/BCCD_Dataset on GitHub; MIT licence)
"""
import csv, os, subprocess, sys
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data_utils

CACHE = data_utils.CACHE


def clone(url, name):
    path = os.path.join(CACHE, name)
    if not os.path.isdir(path):
        os.makedirs(CACHE, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "-q", url, path], check=True)
    return path


# ---------------------------------------------------------------- segmentation
def load_segmentation(size=96):
    """Returns dict: images (n,size,size) float 0..1; lungs, opacity, heart (n,size,size) 0/1; names."""
    npz = os.path.join(CACHE, f"covseg_{size}.npz")
    if os.path.exists(npz):
        d = np.load(npz, allow_pickle=True)
        return {k: d[k] for k in d.files}
    from PIL import Image
    root = clone("https://github.com/GeneralBlockchain/covid-19-chest-xray-segmentations-dataset.git", "covseg")
    rows = list(csv.DictReader(open(os.path.join(root, "structure.csv"), encoding="utf-8", errors="ignore")))
    names = sorted(set(r["Filename"] for r in rows))
    groups = {"lungs": ("COVID-19 Left Lung", "COVID-19 Right Lung"),
              "opacity": ("COVID-19 Ground Glass Opacities", "COVID-19 Consolidation"),
              "heart": ("COVID-19 Cardiomediastinum",)}
    out = {"images": [], "names": names, **{g: [] for g in groups}}
    for n in names:
        im = Image.open(os.path.join(root, "images", n)).convert("L")
        W, H = im.size
        full = {g: np.zeros((H, W), bool) for g in groups}
        for r in rows:
            if r["Filename"] != n or not r["Mask"]:
                continue
            m = np.array(Image.open(os.path.join(root, r["Mask"])).convert("RGBA"))
            on = m[..., :3].max(axis=2) > 0                     # coloured pixels = the structure
            top, left = int(r["Top"]), int(r["Left"])
            h, w = on.shape
            for g, cls in groups.items():
                if r["Class"] in cls:
                    full[g][top:top + h, left:left + w] |= on[:H - top, :W - left]
        out["images"].append(np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0)
        for g in groups:
            mm = Image.fromarray((full[g] * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
            out[g].append((np.asarray(mm) > 127).astype(np.uint8))
    out = {k: (np.array(v) if k != "names" else np.array(v)) for k, v in out.items()}
    np.savez_compressed(npz, **out)
    return out


# ------------------------------------------------------------------- detection
BCCD_CLASSES = ["RBC", "WBC", "Platelets"]

def load_bccd(width=160, height=120):
    """Returns dict: images (n,h,w,3) float 0..1; boxes: list of arrays (k,5) = class, xmin, ymin, xmax, ymax (0..1);
    split: 'train' / 'val' / 'test' per image (the dataset's own ImageSets)."""
    import xml.etree.ElementTree as ET
    from PIL import Image
    root = clone("https://github.com/Shenggan/BCCD_Dataset.git", "bccd")
    base = os.path.join(root, "BCCD")
    split_of = {}
    for sp in ("train", "val", "test"):
        p = os.path.join(base, "ImageSets", "Main", sp + ".txt")
        for line in open(p):
            split_of[line.strip()] = sp
    ids = sorted(split_of)
    images, boxes, splits = [], [], []
    for i in ids:
        im = Image.open(os.path.join(base, "JPEGImages", i + ".jpg")).convert("RGB").resize((width, height), Image.BILINEAR)
        images.append(np.asarray(im, dtype=np.float32) / 255.0)
        t = ET.parse(os.path.join(base, "Annotations", i + ".xml")).getroot()
        W, H = float(t.find("size/width").text), float(t.find("size/height").text)
        b = []
        for o in t.findall("object"):
            bb = o.find("bndbox")
            b.append([BCCD_CLASSES.index(o.find("name").text), float(bb.find("xmin").text) / W, float(bb.find("ymin").text) / H,
                      float(bb.find("xmax").text) / W, float(bb.find("ymax").text) / H])
        boxes.append(np.array(b, dtype=np.float32).reshape(-1, 5))
        splits.append(split_of[i])
    return {"images": np.array(images), "boxes": boxes, "split": np.array(splits), "ids": np.array(ids)}
