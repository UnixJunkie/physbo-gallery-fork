# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Restart calculations by reading existing calculation results
#
# You can read existing action IDs (parameters) and their evaluation values and run PHYSBO in the following flow. 
#
# 1. Load an external file and read the existing action IDs (parameters) and their evaluation values. 
# 2. Register the action ID (parameter) and evaluation value to PHYSBO. 
# 3. Get the parameters for the next execution from PHYSBO.
#
# This can be used in cases where PHYSBO cannot be left open for a long time due to time constraints, and thus cannot be executed interactively.

# %%
import numpy as np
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
# ## Preparing the precomputed data
#
# In the `load_data` function above, all X and t are stored. Here, as precomputed, we get a random list of 20 actoin IDs and their evaluation values.

# %%
import random
random.seed(0)
calculated_ids = random.sample(range(t.size), 20)
print(calculated_ids)
t_initial = t[calculated_ids]

# %% [markdown]
# ## Register action ID (parameter) and evaluation value to PHYSBO.
#
# Register `calculated_ids` and `t[calculated_ids]` as a list in the initial variable `initial_data` of policy.

# %%
# set policy 
policy = physbo.search.discrete.Policy(test_X=X, initial_data=[calculated_ids, t_initial])

# set seed 
policy.set_seed( 0 )

# %% [markdown]
# ## Get the next parameter to be executed from PHYSBO
#
# Perform Bayesian optimization to obtain the next candidate point.

# %%
actions = policy.bayes_search(max_num_probes=1, simulator=None, score="TS", interval=0,  num_rand_basis = 5000)
print(actions, X[actions])

# %% [markdown]
# Perform external calculations on the obtained candidate points, and register the actions and their scores in a file. The process of reading the file again, running the Bayesian optimization, and obtaining the next candidate point is repeated to advance the Bayesian optimization.
