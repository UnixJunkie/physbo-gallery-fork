# Bayesian Optimization for Neural Network Hyperparameter Tuning

This repository contains a Python script that performs hyperparameter optimization for a neural network trained on the MNIST dataset using Bayesian optimization with PHYSBO.

## Requirements

Ensure you have the required dependencies installed before running the script. You can install them using the following command:

```sh
pip install physbo tensorflow numpy
```

## Overview

The script searches for the optimal hyperparameters of a simple feedforward neural network by utilizing Bayesian optimization. The following hyperparameters are considered:

- **Learning rate:** `[0.001, 0.01, 0.1]`
- **Batch size:** `[16, 32, 64]`
- **Number of hidden units:** `[32, 64, 128]`

The optimization process consists of an initial random search followed by Bayesian optimization using Thompson Sampling.

## Script Breakdown

### 1. Defining the Hyperparameter Search Space

The search space consists of all possible combinations of the defined hyperparameters, created using `itertools.product`:

```python
learning_rates = [0.001, 0.01, 0.1]
batch_sizes = [16, 32, 64]
hidden_units = [32, 64, 128]

hyperparameter_space = np.array(list(itertools.product(learning_rates, batch_sizes, hidden_units)))
```

### 2. Loading the Dataset

The MNIST dataset is loaded and normalized to scale pixel values between 0 and 1:

```python
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0
```

### 3. Evaluating Hyperparameters

A function is defined to train and evaluate a neural network for a given set of hyperparameters:

```python
def evaluate_hyperparams(actions):
    for action in actions:
        lr, batch_size, hidden_units = hyperparameter_space[action]
        
        model = Sequential([
            Flatten(input_shape=(28, 28)),
            Dense(int(hidden_units), activation="relu"),
            Dense(10, activation="softmax")
        ])
        
        model.compile(optimizer=Adam(learning_rate=lr),
                      loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])
        
        model.fit(x_train, y_train, batch_size=int(batch_size), epochs=3, verbose=0)
        _, accuracy = model.evaluate(x_test, y_test, verbose=0)
        results.append(accuracy)
    return np.array(results)
```

### 4. Bayesian Optimization with PHYSBO

Bayesian optimization is performed in two stages:

1. **Initial random search** to explore the parameter space.
2. **Bayesian optimization using Thompson Sampling (TS)** for guided exploration:

```python
policy = physbo.search.discrete.policy(hyperparameter_space)
policy.random_search(max_num_probes=5, simulator=evaluate_hyperparams)
policy.bayes_search(
    max_num_probes=10,
    num_search_each_probe=1,
    num_rand_basis=500,
    interval=3,
    simulator=evaluate_hyperparams,
    score="TS"
)
```

### 5. Retrieving the Best Hyperparameters

The best-performing hyperparameter set is extracted from the optimization history:

```python
best_scores, best_actions = policy.history.export_sequence_best_fx()
best_hyperparams = hyperparameter_space[best_actions[-1]]

print(f"Best Accuracy: {best_scores[-1]}")
print(f"Best Hyperparameters: Learning Rate={best_hyperparams[0]}, Batch Size={best_hyperparams[1]}, Hidden Units={best_hyperparams[2]}")
```

## Running the Script

Run the script using:

```sh
python bayesian_hyperparam_search.py
```

The output will display the best accuracy and the corresponding optimal hyperparameters.

## References
- [PHYSBO Documentation](https://github.com/issp-center-dev/PHYSBO)
- [TensorFlow Documentation](https://www.tensorflow.org/api_docs)
- This project was created using [PHYSBO Assistant](https://chatgpt.com/g/g-67a9160b40588191b66c6aa241e4c5ec-physbo-assistant).

- [PHYSBO Documentation](https://github.com/issp-center-dev/PHYSBO)
- [TensorFlow Documentation](https://www.tensorflow.org/api_docs)

## License

This project is licensed under the MIT License.

## Author

Kazuyoshi Yoshimi (ISSP, Univ. of Tokyo).

