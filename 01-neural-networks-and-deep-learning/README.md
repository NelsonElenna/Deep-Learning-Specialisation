# Course 1 · Neural Networks and Deep Learning

All notebooks are saved with their outputs. `dnn.py` is my L-layer network (initialise, forward, backward, update, predict, AUC), written in the notebooks above and reused by later ones.

| Notebook | What it covers | Real data |
|---|---|---|
| [01_numpy_basics_and_vectorisation](01_numpy_basics_and_vectorisation.ipynb) | Broadcasting, reshaping images, stable softmax, loss functions, loops vs vectorised (150 to 700x faster) | MNIST, Pima diabetes, a chest X-ray |
| [02_logistic_regression_as_a_neuron](02_logistic_regression_as_a_neuron.ipynb) | Sigmoid neuron, cost, gradient check, learning rates; 95.9% test accuracy sandal vs sneaker | Fashion-MNIST |
| [03_shallow_network_one_hidden_layer](03_shallow_network_one_hidden_layer.ipynb) | One hidden layer, backprop by hand, zero-initialisation failure, hidden units vs decision boundary (no gain on two noisy features) | Pima diabetes (glucose, BMI) |
| [04_deep_network_step_by_step](04_deep_network_step_by_step.ipynb) | L-layer network piece by piece, gradient check on every layer (under 1e-6), training T-shirt vs shirt (83.9% test) | Fashion-MNIST |
| [05_does_depth_help_fashion_pair](05_does_depth_help_fashion_pair.ipynb) | Logistic regression vs shallow vs deep, learning rate per model chosen on validation, 3 seeds; depth did not help and one deep run failed to train | Fashion-MNIST |
| [06_application_chest_xray_depth](06_application_chest_xray_depth.ipynb) | **Medical application:** COVID-19 vs other pneumonia with a patient-level 5-fold split; all networks memorise (train AUC 0.93 to 1.00), CV AUC 0.66 to 0.71; view-shortcut check | Chest X-rays |

The chest X-rays come from the public COVID-19 image data collection (Cohen et al., 2020) and are downloaded on first use (see the root README).
