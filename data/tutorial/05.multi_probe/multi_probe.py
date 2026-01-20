# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.0
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Search multiple candidates at once
#
# This is a tutorial for evaluating two or more candidates at once in a single search step.

# %%
import numpy as np
import matplotlib.pyplot as plt
import physbo


# %% [markdown]
# ## Prepare the search candidate data
#
# As the previous tutorials, save the dataset file [s5-210.csv](https://raw.githubusercontent.com/issp-center-dev/PHYSBO/master/examples/grain_bound/data/s5-210.csv) and load dataset from this file as the following:

# %%
def load_data():
    A =  np.asarray(np.loadtxt('s5-210.csv',skiprows=1, delimiter=',') )
    X = A[:,0:3]
    t  = -A[:,3]
    return X, t

X, t = load_data()
X = physbo.misc.centering(X)


# %% [markdown]
# ## Definition of simulator 

# %%
class Simulator:
    def __init__(self, t):
        self.t = t

    def __call__( self, action ):
        return self.t[action]

simulator = Simulator(t)

# Example of running the simulator
simulator([1,12,123])

# %% [markdown]
# ## Performing optimizations

# %%
# set policy
policy = physbo.search.discrete.Policy(test_X=X)

# set seed
policy.set_seed( 0 )

# %% [markdown]
# `num_search_each_probe` allows you to specify the number of candidates to evaluate in each search step.
#
# In the following example, the simulator will be evaluated 2 × 10 = 20 times by random search and 8 × 10 = 80 times by Bayesian optimization. 
#
# **argument**.  
#
# - `max_num_probes`: Number of search steps.  
# - `num_search_each_probe`: Number of candidates to evaluate at each search step.

# %%
res = policy.random_search(
    max_num_probes=2, num_search_each_probe=10, simulator=simulator
)

res = policy.bayes_search(
    max_num_probes=8,
    num_search_each_probe=10,
    simulator=simulator,
    score="EI",
    interval=2,
    num_rand_basis=100,
)


# %% [markdown]
# ## Checking results

# %%
plt.plot(res.fx[0:res.total_num_search])

# %%
best_fx, best_action = res.export_all_sequence_best_fx()
plt.plot(best_fx)

# %% [markdown]
# With `res.export_sequence_best_fx()`, you can get the best value obtained at each step and the history of the action.  
#
# The difference between `res.export_all_sequence_best_fx()` and `res.export_all_sequence_best_fx()` is that the information is not for each evaluation of the simulator, but for each search step.  In this case, the total number of steps is 10, and the number of evaluations is 100.

# %%
best_fx, best_action = res.export_sequence_best_fx()
plt.plot(best_fx)
