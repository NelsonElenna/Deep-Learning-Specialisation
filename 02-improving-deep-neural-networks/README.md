# Course 2 · Improving Deep Neural Networks

`dnn_tools.py` is my network with every option from the course: initialisation methods, L2, dropout, mini-batches, momentum / RMSprop / Adam, learning-rate decay, softmax output and a gradient check.

| Notebook | What it covers | Real data |
|---|---|---|
| [01_initialization](01_initialization.ipynb) | Zeros, small, large and He starting weights; zeros learn nothing, large weights start at cost 14, 0.01 weights vanish in a 10-layer net while He trains it | Fashion-MNIST |
| [02_regularization](02_regularization.ipynb) | L2, dropout and early stopping on a 400-image training set; the validation cost rises from epoch 12 but accuracy does not drop, and none of the regularizers helped accuracy | Fashion-MNIST |
| [03_gradient_checking](03_gradient_checking.ipynb) | Check passes on correct code (with L2 and dropout), catches three planted bugs, effect of epsilon | Fashion-MNIST |
| [04_optimization_algorithms](04_optimization_algorithms.ipynb) | Batch size, gradient descent vs momentum vs RMSprop vs Adam with a learning rate per optimizer chosen on validation, learning-rate decay; Adam best (84.7% on 10 classes) | Fashion-MNIST |
| [05_autodiff_from_scratch](05_autodiff_from_scratch.ipynb) | What a framework does: a 60-line reverse-mode autodiff, gradients equal my hand-written backprop (5.6e-17), same training result | Fashion-MNIST |
| [06_application_chest_xray_training_tools](06_application_chest_xray_training_tools.ipynb) | **Medical application:** Adam, mini-batches, L2 and dropout on the chest X-ray task; they cut memorisation (train AUC 0.99 to 0.85) but not test AUC (0.67 to 0.71) | Chest X-rays |

Course 3 of the specialization (Structuring Machine Learning Projects) has no programming exercises.
