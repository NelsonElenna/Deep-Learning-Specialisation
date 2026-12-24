"""
Loaders for the real public data used in Course 5. Everything is downloaded on first use into data/cache/ (git-ignored).
Only the standard library and NumPy are used.
"""
import sys, os, io, re, csv, gzip, zipfile
import numpy as np
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/..")
import data_utils

HERE = os.path.dirname(os.path.abspath(__file__))
NLTK = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/{}.zip"


def local_text(name):
    """Small text files that live in this folder (data/dinos.txt, data/shakespeare.txt)."""
    return open(os.path.join(HERE, "data", name), encoding="utf-8").read()


def ecg():
    """A real 5-minute ECG recording (MIT-BIH Arrhythmia Database record 208, as shipped with SciPy's datasets), 360 Hz.
    Returns millivolts and the sampling rate."""
    path = data_utils.download("https://raw.githubusercontent.com/scipy/dataset-ecg/main/ecg.dat", "ecg.dat")
    with np.load(path) as f:
        raw = f["ecg"].astype(float)
    return (raw - 1024) / 200.0, 360


def glove(max_words=40000):
    """GloVe 50-d vectors (Pennington et al., 6B tokens Wikipedia + Gigaword); the first `max_words` words by frequency."""
    path = data_utils.download("https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz")
    words, vecs = [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.rstrip().split(" ")
            words.append(p[0]); vecs.append(np.asarray(p[1:], dtype=np.float32))
            if len(words) >= max_words: break
    return words, np.stack(vecs)


def movie_reviews():
    """Pang & Lee polarity data v2.0 (2000 reviews, 1000 positive / 1000 negative) from the NLTK data repository.
    Returns texts and labels (1 = positive)."""
    zf = zipfile.ZipFile(data_utils.download(NLTK.format("movie_reviews")))
    texts, labels, ids = [], [], []
    for n in sorted(zf.namelist()):
        if n.endswith(".txt"):
            texts.append(zf.read(n).decode("utf-8", "ignore")); labels.append(1 if "/pos/" in n else 0); ids.append(n)
    return texts, np.array(labels), ids


def translation_pairs(max_words=12, limit=None):
    """English-French sentence pairs from the Europarl subset in the NLTK 'comtrans' corpus."""
    zf = zipfile.ZipFile(data_utils.download(NLTK.format("comtrans")))
    lines = zf.read("comtrans/alignment-en-fr.txt").decode("latin-1").split("\n")
    pairs = []
    for i in range(0, len(lines) - 2, 3):
        en, fr = lines[i].strip().lower(), lines[i + 1].strip().lower()
        if en and fr and len(en.split()) <= max_words and len(fr.split()) <= max_words:
            pairs.append((en, fr))
    return pairs[:limit] if limit else pairs


def treebank_tagged():
    """Penn Treebank WSJ sample (NLTK data): list of sentences, each a list of (word, POS tag)."""
    zf = zipfile.ZipFile(data_utils.download(NLTK.format("treebank")))
    sents = []
    for n in sorted(zf.namelist()):
        if n.endswith(".mrg"):
            text = zf.read(n).decode("utf-8", "ignore")
            for tree in re.split(r"\n\( \(", "\n" + text):
                toks = [(w, t) for t, w in re.findall(r"\(([^\s()]+) ([^\s()]+)\)", tree) if t != "-NONE-"]
                if len(toks) >= 3: sents.append(toks)
    return sents


def clinical_notes():
    """The free-text radiology notes of the COVID-19 chest X-ray collection (Cohen et al.): rows with a note.
    Returns dicts with patientid, finding, note."""
    path = data_utils.download("https://raw.githubusercontent.com/ieee8023/covid-chestxray-dataset/master/metadata.csv", "cxr_metadata.csv")
    rows = list(csv.DictReader(io.StringIO(open(path, encoding="utf-8", errors="ignore").read())))
    return [dict(patientid=r["patientid"], finding=r["finding"], note=r["clinical_notes"].strip()) for r in rows if r["clinical_notes"].strip()]


def analogy_questions():
    """Google word-analogy test set (Mikolov et al., 2013): dict category -> list of (a, b, c, d) meaning a:b :: c:d."""
    path = data_utils.download("https://raw.githubusercontent.com/nicholas-leonard/word2vec/master/questions-words.txt", "questions-words.txt")
    out, cat = {}, None
    for line in open(path, encoding="utf-8"):
        if line.startswith(":"):
            cat = line[1:].strip(); out[cat] = []
        elif line.strip():
            out[cat].append(tuple(line.lower().split()))
    return out
