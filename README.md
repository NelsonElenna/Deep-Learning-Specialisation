# Deep Learning Specialization: My Implementations

My notes and code from the Deep Learning Specialization by Andrew Ng (DeepLearning.AI). The course labs use TensorFlow. Here I rebuilt each idea **from scratch in NumPy**, checked it numerically, and ran it on **real public data** instead of toy examples. Each course ends with a **medical application** on real data: chest X-rays for Courses 1, 2 and 4, and ECG and radiology notes for Course 5.

**Author:** Elenna Nelson Chinaemezu

Progress: all courses with programming work (1, 2, 4 and 5) are complete.

## Contents

| Folder | Course |
|---|---|
| [01-neural-networks-and-deep-learning](01-neural-networks-and-deep-learning/) | Course 1: logistic regression as a neuron, shallow and deep networks, application to chest X-rays |
| [02-improving-deep-neural-networks](02-improving-deep-neural-networks/) | Course 2: initialisation, regularization, gradient checking, optimizers, autodiff, application to chest X-rays |
| [03-convolutional-neural-networks](03-convolutional-neural-networks/) | Course 4: convolution and pooling from scratch, ResNets, transfer learning, detection, segmentation, triplet loss, style transfer, application to chest X-rays |
| [04-sequence-models](04-sequence-models/) | Course 5: RNN and LSTM from scratch, character language models, word vectors, sentiment, ECG beat tagging, attention translation, Transformer, application to clinical notes |

(Course 3, Structuring Machine Learning Projects, has no code.)

## About the data

Nothing is stored in this repo. Everything is downloaded from public sources the first time it is needed and cached in `data/cache/` (ignored by git). You need internet on the first run.

- **MNIST** (LeCun et al.) and **Fashion-MNIST** (Xiao et al., 2017) from their public GitHub mirrors.
- **Pima Indians diabetes** table (Smith et al., 1988), public CSV copy on GitHub.
- **Radiologist-drawn lung and opacity masks** for 100 X-rays: [covid-19-chest-xray-segmentations-dataset](https://github.com/GeneralBlockchain/covid-19-chest-xray-segmentations-dataset) (CC BY 4.0, per-image licences in its metadata).
- **Blood cells:** the [BCCD dataset](https://github.com/Shenggan/BCCD_Dataset) (364 smear images with boxes, MIT licence).
- **Pretrained VGG16 / VGG19 weights** from the Keras deep-learning-models releases on GitHub (ImageNet training).
- **Text and signals (Course 5):** a 5-minute ECG recording (MIT-BIH Arrhythmia Database record 208, Moody & Mark, as shipped in SciPy's `dataset-ecg`); [GloVe 50-d vectors](https://nlp.stanford.edu/projects/glove/) (Pennington et al., via the gensim-data GitHub release); the Google word-analogy test set (Mikolov et al., 2013); movie review polarity data v2.0 (Pang & Lee, 2004), the Europarl English-French sample (Koehn) and the Penn Treebank WSJ sample, all from the NLTK data repository; the course's `dinos.txt` and `shakespeare.txt` are included in `04-sequence-models/data/` (the sonnets are public domain).
- **Chest X-rays:** the [COVID-19 image data collection](https://github.com/ieee8023/covid-chestxray-dataset) (Cohen JP, Morrison P, Dao L, arXiv:2003.11597, 2020). Each image has its own licence (mostly CC BY and CC BY-NC-SA); read the dataset page before reusing the images. The figures saved in the notebooks show downsampled copies.

The medical results are small experiments on a small, mixed-source collection. They show how the methods behave and are **not evidence of clinical performance**. I report what I measured, including the results that were disappointing.

## Running

```bash
git clone https://github.com/<your-username>/deep-learning-specialization.git
cd deep-learning-specialization
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Notebooks in `03-convolutional-neural-networks` that load the segmentation or blood-cell data use `git clone` on first run, so `git` must be installed.

Run notebooks from top to bottom; keep the folder structure. Seeds are fixed, so results should match the saved outputs. Only NumPy and Matplotlib are used (plus Pillow to decode the image files, h5py to read the pretrained weight file and Jupyter to run notebooks): no TensorFlow, PyTorch, scikit-learn or pandas.

## License

Code and text: MIT (see [LICENSE](LICENSE)). Data keeps the terms of its sources.
