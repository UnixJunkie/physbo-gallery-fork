import numpy as np
import itertools
import physbo
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.datasets import mnist

# Define search space
learning_rates = [0.001, 0.01, 0.1]
batch_sizes = [16, 32, 64]
hidden_units = [32, 64, 128]

# Create all possible combinations
hyperparameter_space = np.array(list(itertools.product(learning_rates, batch_sizes, hidden_units)))

# Load dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0  # Normalize

def evaluate_hyperparams(actions):
    """ Train and evaluate neural network for given hyperparameter index """
    results = []
    for action in actions:
        lr, batch_size, hidden_units = hyperparameter_space[action]
        
        # Build model
        model = Sequential([
            Flatten(input_shape=(28, 28)),
            Dense(int(hidden_units), activation="relu"),
            Dense(10, activation="softmax")
        ])
        
        model.compile(optimizer=Adam(learning_rate=lr), 
                      loss="sparse_categorical_crossentropy", 
                      metrics=["accuracy"])
        
        # Train model
        model.fit(x_train, y_train, batch_size=int(batch_size), epochs=3, verbose=0)
        
        # Evaluate model
        _, accuracy = model.evaluate(x_test, y_test, verbose=0)
        results.append(accuracy)
    return np.array(results)

# Define PHYSBO policy
policy = physbo.search.discrete.policy(hyperparameter_space)

# Perform initial random search
policy.random_search(max_num_probes=5, simulator=evaluate_hyperparams)

# Bayesian Optimization using Thompson Sampling (TS)
policy.bayes_search(
    max_num_probes=10,  # Number of optimization iterations
    num_search_each_probe=1,
    num_rand_basis=500,
    interval=3,
    simulator=evaluate_hyperparams,
    score="TS"  # Thompson Sampling
)

# Retrieving the best hyperparameters
best_scores, best_actions = policy.history.export_sequence_best_fx()
best_hyperparams = hyperparameter_space[best_actions[-1]]

print(f"Best Accuracy: {best_scores[-1]}")
print(f"Best Hyperparameters: Learning Rate={best_hyperparams[0]}, Batch Size={best_hyperparams[1]}, Hidden Units={best_hyperparams[2]}")
