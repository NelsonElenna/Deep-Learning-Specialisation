# Course 4 · Convolutional Neural Networks

My own CNN toolbox in NumPy, then the course topics on real images. Everything is checked against finite-difference gradients, and the medical notebooks use real public data.

**Files**
- `conv_layers.py`: convolution (im2col), max / average / global pooling, ReLU, dense, dropout, batch norm, nearest-neighbour upsampling, residual blocks, channel concatenation, losses, Adam and a gradient checker.
- `vgg_numpy.py`: pretrained VGG16 / VGG19 (ImageNet weights, read with `h5py`) run in NumPy, plus a version that runs backwards to the pixels for style transfer.
- `cnn_data.py`: loaders for the radiologist-segmented chest X-rays and the blood-cell detection data (both cloned from GitHub on first use, so `git` must be installed).
- `cxr_eval.py`: the patient-level evaluation used on the chest X-ray task (folds, AUC, patient bootstrap, sensitivity/specificity, view-only check).

| Notebook | What it covers | Real data |
|---|---|---|
| [01_convolution_and_pooling_from_scratch](01_convolution_and_pooling_from_scratch.ipynb) | Conv forward/backward checked against a plain loop (1e-15) and finite differences (1e-10), pooling, upsampling, batch norm, filters on an X-ray, 530,000x fewer weights than a dense layer | Chest X-rays |
| [02_cnn_vs_dense_fashion_mnist](02_cnn_vs_dense_fashion_mnist.ipynb) | Small CNN vs dense net, 3 seeds: 84.1% vs 83.1% mean test accuracy with 5.6x fewer weights; shirts stay hard | Fashion-MNIST |
| [03_resnet_plain_vs_residual](03_resnet_plain_vs_residual.ipynb) | Plain vs residual networks at 4, 10 and 20 layers: plain skips with He init made 20 layers *worse* (40.7%); shrinking the last conv of each block fixed it (71.1% vs 64.0% plain) | Fashion-MNIST |
| [04_transfer_learning_vgg16_features](04_transfer_learning_vgg16_features.ipynb) | **Medical:** frozen VGG16 features + logistic regression on chest X-rays: AUC 0.80 (block 3), better than every pixel-based network; random-weight control gets 0.76 | Chest X-rays |
| [05_object_detection_blood_cells](05_object_detection_blood_cells.ipynb) | **Medical:** YOLO-style detector with my own IoU, NMS and loss on blood smears: AP 0.75 (white cells), 0.59 (red), 0.06 (platelets, too small) | BCCD blood cells |
| [06_unet_lung_segmentation](06_unet_lung_segmentation.ipynb) | **Medical:** U-Net on 100 radiologist-segmented X-rays: Dice 0.88 (lungs), 0.54 (opacities) on 20 test images; skip connections made no measurable difference | Chest X-rays with masks |
| [07_face_style_verification_triplet_loss](07_face_style_verification_triplet_loss.ipynb) | Triplet loss and one-shot verification, applied to "same patient or not" on unseen patients: AUC 0.82 vs 0.77 for raw pixels, but worse top-1 retrieval | Chest X-rays |
| [08_neural_style_transfer](08_neural_style_transfer.ipynb) | Style transfer with a hand-written backward pass through VGG19; X-ray content with blood-smear and X-ray styles | Chest X-rays, blood smear |
| [09_application_chest_xray_cnn](09_application_chest_xray_cnn.ipynb) | **Medical application:** small CNN from scratch, patient-level 5-fold CV, 2 seeds: AUC 0.69, no better than dense nets, below the VGG features; saliency check for border shortcuts | Chest X-rays |

The first run of notebooks 04 and 08 downloads the pretrained weights (about 60 MB for VGG16, 80 MB for VGG19). Notebooks 03, 05, 06, 07 and 09 take roughly 5 to 15 minutes each on a laptop CPU.

Course 3 of the specialization (Structuring Machine Learning Projects) has no programming exercises.
