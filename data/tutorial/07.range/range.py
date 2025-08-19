# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.2
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Optimization in Continuous Space
#
# In the tutorials so far, we have been discretizing the feature space to perform Bayesian optimization.
# PHYSBO can also optimize while keeping quantities continuous.
#
# As an algorithm for maximizing the acquisition function in continuous space, random search is implemented.
# Additionally, you can use [ODAT-SE](https://github.com/issp-center-dev/ODAT-SE) as an optimization library.
# This can be installed using `pip`.
#
# ```bash
# python3 -m pip install odatse
# ```

# %% [markdown]
# ## Basic Usage
#
# First, import the necessary modules.

# %%
import numpy as np
import physbo
import matplotlib.pyplot as plt


# %% [markdown]
# The function `simulator` to be optimized, unlike the discrete version which received candidate point numbers `action` as input, in the continuous version directly receives coordinates `x` as input.
# `x` is an array of size $N\times D$, where $N$ is the number of data points to compute and $D$ is the dimensionality of the features.

# %%
def simulator(x):
    return -np.sum(x**2, axis=1)


# %% [markdown]
# The lower and upper bounds of the feature space are specified by `min_X` and `max_X` respectively.

# %%
min_X = [-2.0, -2.0]
max_X = [2.0, 2.0]

# %% [markdown]
# The continuous space version of the `Policy` class is `physbo.search.range.Policy`.
# The constructor takes `min_X` and `max_X` as parameters.
# Also, similar to the discrete space version, you can enable parallel execution by passing `mpi4py.MPI.Comm` as `comm`.
# You can also set the random seed using the `set_seed` method.

# %%
seed = 31415
policy = physbo.search.range.Policy(min_X=min_X, max_X=max_X)
policy.set_seed(seed)

# %% [markdown]
# Once the `Policy` class is created, you can execute optimization following the same flow as the discrete space version.
# First, to create initial training data for learning the surrogate model, execute `random_search`.

# %%
policy.random_search(max_num_probes=10, simulator=simulator)

# %% [markdown]
# Next, execute Bayesian optimization with `bayes_search`.

# %%
res = policy.bayes_search(max_num_probes=10, simulator=simulator, score="EI")

# %% [markdown]
# The return value `res` of the `bayes_search` function contains the process of Bayesian optimization.
# Using the `export_sequence_best_fx` method, you can obtain the optimization results at each step.

# %%
best_fx, best_X = res.export_sequence_best_fx()

plt.plot(best_fx, "o-")

# %% [markdown]
# ## Acquisition Function Optimization Algorithm
#
# For acquisition function optimization, random search is performed by default.
# This means that `nsamples = 1000` candidate points are randomly selected, and the point with the largest acquisition function among them is chosen.
# To change the value of `nsamples`, use `physbo.search.optimizer.random.Optimizer`.
# For example, if you want to set `nsamples = 100`, create `random_optimizer` as follows and pass it to the `optimizer` keyword of the `bayes_search` function.

# %%
random_optimizer = physbo.search.optimize.random.Optimizer(min_X=min_X, max_X=max_X, nsamples=100)

policy = physbo.search.range.Policy(min_X=min_X, max_X=max_X)
policy.set_seed(seed)
policy.random_search(max_num_probes=10, simulator=simulator)

res = policy.bayes_search(max_num_probes=10, simulator=simulator, score="EI", optimizer=random_optimizer)

best_fx, best_X = res.export_sequence_best_fx()

plt.plot(best_fx, "o-")

# %% [markdown]
# Using optimizers other than `physbo.search.optimizer.random.Optimizer`, you can utilize maximization algorithms other than random search.
# PHYSBO provides an optimizer using ODAT-SE: `physbo.search.optimize.odatse.Optimizer`.
# This library can solve optimization problems using five algorithms:
#
# - "exchange": Replica exchange Monte Carlo method
# - "pamc": Population annealing Monte Carlo method
# - "minsearch": Nelder-Mead method
# - "mapper": Grid search
# - "bayes": Bayesian optimization
#
# The algorithms and hyperparameters of ODAT-SE are specified using a dictionary equivalent to the `[algorithm]` section of the [ODAT-SE input file](https://issp-center-dev.github.io/ODAT-SE/manual/main/en/input.html#algorithm).
#
# The `physbo.search.optimize.odatse.default_alg_dict` function creates a template for this dictionary, so modify the parameters as needed.

# %%
import physbo.search.optimize.odatse
odatse_alg_dict = physbo.search.optimize.odatse.default_alg_dict(min_X=min_X, max_X=max_X, algorithm_name="exchange")

# show the default parameters for the exchange algorithm
odatse_alg_dict

# %% [markdown]
# Pass `odatse_alg_dict` to `physbo.search.optimize.odatse.Optimizer` to create the optimizer `odatse_optimizer`.
# By passing this to the `optimizer` keyword of the `bayes_search` function, similar to `random_optimizer`, you can perform optimization using ODAT-SE.

# %%
odatse_optimizer = physbo.search.optimize.odatse.Optimizer(alg_dict=odatse_alg_dict)

policy = physbo.search.range.Policy(min_X=min_X, max_X=max_X)
policy.set_seed(seed)
policy.random_search(max_num_probes=10, simulator=simulator)

res = policy.bayes_search(max_num_probes=10, simulator=simulator, optimizer=odatse_optimizer, score="EI")

# %%
best_fx, best_X = res.export_sequence_best_fx()

plt.plot(best_fx, "o-")
