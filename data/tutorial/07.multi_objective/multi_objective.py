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
# # Multi-objective optimization
#
# When there are multiple objective functions ($p$) to be optimized, multi-objective optimization is used.  
# Note that in this tutorial, "solution" means the pair of objective functions $y = (y_1(x), y_2(x), \dots, y_p(x))$.  
# Define the solution size relation $\prec$ as follows.  
#
# $y \prec y^{'}\Longleftrightarrow \forall \ i \le p, y_i \le y^{'}_i  \land \exists \ j \le p, y_j < y^{'}_j$ 
#
# A **Pareto solution** (in the maximization problem) is one in which no solution is larger than itself satisfying the above relations.  
# In other words, if you try to improve the value of any objective function, one of the other objective functions will deteriorate.  
# When there is a trade-off between objective functions, there are multiple Pareto solutions, and the numerical task is to find them efficiently.
#
# PHYSBO implements a Bayesian optimization method to find Pareto solutions efficiently.  

# %%
import time
import numpy as np
import matplotlib.pyplot as plt
import physbo
# %matplotlib inline

seed = 12345
num_random_search = 10
num_bayes_search = 40


# %% [markdown]
# ## Test functions
#
# In this tutorial, we will use VLMOP2, which is a benchmark function for multi-objective optimization.  
# The number of objective functions is two.
#
# $$
# \begin{split}
#     y_1(\vec{x}) &= 1 - \exp\left[-\sum_{i=1}^N\left( x_i - 1/\sqrt{N}\right)^2\right] \\
#     y_2(\vec{x}) &= 1 - \exp\left[-\sum_{i=1}^N\left( x_i + 1/\sqrt{N}\right)^2\right],
# \end{split}
# $$
#
# where $y_1$ and $y_2$ have minimums at $x_1 = x_2 = \cdots x_N = 1/\sqrt{N}$ and $x_1 = x_2 = \cdots x_N = -1/\sqrt{N}$, respectively, both of which are 0. Also, the upper bound is 1.
#
# Since PHYSBO solves a maximization problem, the objective function is again multiplied by -1.
#
# - Refernce
#     - Van Veldhuizen, David A. Multiobjective evolutionary algorithms: classifications, analyses, and new innovations. No. AFIT/DS/ENG/99-01. AIR FORCE INST OF TECH WRIGHT-PATTERSONAFB OH SCHOOL OF ENGINEERING, 1999.

# %%
def vlmop2_minus(x):
    n = x.shape[1]
    y1 = 1 - np.exp(-1 * np.sum((x - 1/np.sqrt(n)) ** 2, axis = 1))
    y2 = 1 - np.exp(-1 * np.sum((x + 1/np.sqrt(n)) ** 2, axis = 1))

    return np.c_[-y1, -y2]


# %% [markdown]
# ## Preparation of search candidate data
#
# Let the input space $\vec{x}$ be two-dimensional, and generate a grid of candidate points on [-2, 2] × [-2, 2].

# %%
min_X = np.array([-2.0, -2.0])
max_X = np.array([2.0, 2.0])

test_X = physbo.search.utility.make_grid(min_X=min_X, max_X=max_X, num_X=101)

# %%
test_X

# %%
test_X.shape


# %% [markdown]
# ## Definition of simulator

# %%
class Simulator(object):
    def __init__(self, X):
        self.t = vlmop2_minus(X)
    
    def __call__( self, action):
        return self.t[action]


# %%
simu = Simulator(test_X)

# %% [markdown]
# ## Plotting the functions
#
# Let's plot each of the two objective functions.  The first objective function has a peak in the upper right corner, and the second objective function has a trade-off with a peak in the lower left corner (The star is the position of the peak.).
#
# ### First objective function

# %%
plt.figure()
plt.imshow(simu.t[:,0].reshape((101,101)), vmin=-1.0, vmax=0.0, origin="lower", extent=[-2.0, 2.0, -2.0, 2.0])
plt.title("objective 1")
plt.colorbar()
plt.plot([1.0/np.sqrt(2.0)], [1.0/np.sqrt(2.0)], '*')
plt.show()

# %% [markdown]
# ### Second objective function

# %%
# plot objective 2
plt.figure()
plt.imshow(simu.t[:,1].reshape((101,101)), vmin=-1.0, vmax=0.0, origin="lower", extent=[-2.0, 2.0, -2.0, 2.0])
plt.title("objective 2")
plt.colorbar()
plt.plot([-1.0/np.sqrt(2.0)], [-1.0/np.sqrt(2.0)], '*')
plt.show()

# %% [markdown]
# ## Performing optimizations.
#
# ## Setting policy
#
# Use `physbo.search.discrete_multi.Policy` for multi-objective optimization.  
# Specify the number of objective functions in `num_objectives`.

# %%
policy = physbo.search.discrete_multi.Policy(test_X=test_X, num_objectives=2)
policy.set_seed(seed)

# %% [markdown]
# As with the usual usage of `physbo.search.discrete.Policy` (with one objective function), optimization is done by calling the `random_search` or `bayes_search` methods.  The basic API and usage are roughly the same as `discrete.policy`.

# %% [markdown]
# ### Random search
#
# In this tutorial, we will perform 10 (`num_random_search`) random sampling steps and 40 (`num_bayes_search`) Bayesian optimization steps.
# For comparison, we will also carry out 50 (`num_random_search + num_bayes_search`) random sampling steps.

# %%
policy = physbo.search.discrete_multi.Policy(test_X=test_X, num_objectives=2)
policy.set_seed(seed)

res_random = policy.random_search(
    max_num_probes=num_random_search + num_bayes_search, simulator=simu
)

# %% [markdown]
# The evaluation value of the objective function (the array) and the action ID at that time are displayed.  
# It also displays a message when the Pareto set is updated.
#
# If you want to display the contents of the Pareto set when it is updated, specify `disp_pareto_set=True`.  
# Pareto set is sorted in ascending order of the first objective function value. 

# %%
policy = physbo.search.discrete_multi.Policy(test_X=test_X, num_objectives=2)
policy.set_seed(seed)
res_random = policy.random_search(
    max_num_probes=num_random_search + num_bayes_search,
    simulator=simu,
    disp_pareto_set=True,
)

# %% [markdown]
# ### Checking results
#
#  #### History of evaluation values

# %%
res_random.fx[0:res_random.num_runs]

# %% [markdown]
# #### Obtaining the Pareto solution

# %%
front, front_num = res_random.export_pareto_front()
front, front_num

# %% [markdown]
# #### Plotting the solution (evaluated value)
#
# Note again that the space to be plotted is $y = (y_1, y_2)$ and not $x = (x_1, x_2)$.
#
# The red plot is the Pareto solution.

# %%
fig, ax = plt.subplots(figsize=(7, 7))
physbo.search.utility.plot_pareto_front_all(res_random, ax=ax)
ax.set_xlim(-1, 0)
ax.set_ylim(-1, 0)
ax.set_title("random search")

# %% [markdown]
# #### Calculate the volume of the dominated region
#
# A solution that is not a Pareto solution, i.e., a solution $y$ for which there exists a solution $y'$ that is better than itself, is called a inferior solution ($\exists y' y\prec y'$).  The volume of the inferior solution region, which is the space occupied by inferior solutions in the solution space (a subspace of the solution space), is one of the indicators of the results of multi-objective optimization.  The larger this value is, the more good Pareto solutions are obtained.`res_random.pareto.volume_in_dominance(ref_min, ref_max)` calculates the volume of the inferior solution region in the hyper-rectangle specified by `ref_min` and `ref_max`.

# %%
VID_random = res_random.pareto.volume_in_dominance([-1,-1],[0,0])
VID_random

# %% [markdown]
# ## Bayesian optimization
#
# For `bayes_search` in the multi-objective case, `score` can be selected from the following method
#
# - HVPI (HyperVolume-based Probability of Improvement)
# - EHVI (Expected Hyper-Volume Improvement)
# - TS (Thompson Sampling)
#
# The following 50 evaluations (10 random searches + 40 Bayesian optimizations) will be performed with different scores.

# %% [markdown]
# ### HVPI (HyperVolume-based Probability of Improvement)
#
# The improvement probability of a non-dominated region in a multi-dimensional objective function space is obtained as a score.  
#
# - Reference
#     - Couckuyt, Ivo, Dirk Deschrijver, and Tom Dhaene. "Fast calculation of multiobjective probability of improvement and expected improvement criteria for Pareto optimization." Journal of Global Optimization 60.3 (2014): 575-594.

# %%
policy = physbo.search.discrete_multi.Policy(test_X=test_X, num_objectives=2)
policy.set_seed(seed)

policy.random_search(max_num_probes=num_random_search, simulator=simu, is_disp=False)
time_start = time.time()
res_HVPI = policy.bayes_search(
    max_num_probes=num_bayes_search,
    simulator=simu,
    score="HVPI",
    interval=10,
    is_disp=False,
)
time_HVPI = time.time() - time_start
print(f"Elapsed time: {time_HVPI} seconds")

# %% [markdown]
# #### Plotting the Pareto solution
#
# By specifying `steps_end` and `steps_begin` in `physbo.search.utility.plot_pareto_front_all`, you can set the range of steps to be plotted.
# The appearance of the plot can be customized using `style_common`.
# Additionally, you can individually adjust the appearance of dominated and Pareto points using `style_dominated` and `style_pareto_front`, respectively.
# In the following, we plot the results of the initial random sampling with `marker="+"`, and the subsequent Bayesian optimization results with `marker="o"`.

# %%
fig, ax = plt.subplots(figsize=(7, 7))
physbo.search.utility.plot_pareto_front_all(
    res_HVPI,
    ax=ax,
    steps_end=num_random_search,
    style_common={"marker": "+"},
)
physbo.search.utility.plot_pareto_front_all(
    res_HVPI,
    ax=ax,
    steps_begin=num_random_search,
    style_common={"marker": "o"},
)
ax.set_xlim(-1, 0)
ax.set_ylim(-1, 0)
ax.set_title("HVPI")


# %% [markdown]
# #### Volume of dominated region

# %%
VID_HVPI = res_HVPI.pareto.volume_in_dominance([-1,-1],[0,0])
VID_HVPI

# %% [markdown]
# ### EHVI (Expected Hyper-Volume Improvement)
#
# The expected improvement of the non-dominated region in the multi-dimensional objective function space is obtained as score.  
#
# - Reference
#     - Couckuyt, Ivo, Dirk Deschrijver, and Tom Dhaene. "Fast calculation of multiobjective probability of improvement and expected improvement criteria for Pareto optimization." Journal of Global Optimization 60.3 (2014): 575-594.

# %%
policy = physbo.search.discrete_multi.Policy(test_X=test_X, num_objectives=2)
policy.set_seed(seed)

policy.random_search(max_num_probes=num_random_search, simulator=simu, is_disp=False)
time_start = time.time()
res_EHVI = policy.bayes_search(
    max_num_probes=num_bayes_search,
    simulator=simu,
    score="EHVI",
    interval=10,
    is_disp=False,
)
time_EHVI = time.time() - time_start
print(f"Elapsed time: {time_EHVI} seconds")

# %% [markdown]
# #### Plotting the Pareto solution

# %%
fig, ax = plt.subplots(figsize=(7, 7))
physbo.search.utility.plot_pareto_front_all(
    res_EHVI,
    ax=ax,
    steps_end=num_random_search,
    style_common={"marker": "+"},
)
physbo.search.utility.plot_pareto_front_all(
    res_EHVI,
    ax=ax,
    steps_begin=num_random_search,
    style_common={"marker": "o"},
)
ax.set_xlim(-1, 0)
ax.set_ylim(-1, 0)
ax.set_title("EHVI")


# %% [markdown]
# #### Volume of dominated region

# %%
VID_EHVI = res_EHVI.pareto.volume_in_dominance([-1,-1],[0,0])
VID_EHVI

# %% [markdown]
# ### TS (Thompson Sampling)
#
# In Thompson Sampling for the single objective case, at each candidate (test_X), sampling is performed from the posterior distribution of the objective function, and the candidate with the largest value is recommended as the next search point. In the multi-objective case, one candidate is randomly selected as the next search point from among the candidates with the maximum value based on the Pareto rule for the sampled values, i.e., the Pareto-optimal candidates.
#
# - Reference
#     - Yahyaa, Saba Q., and Bernard Manderick. "Thompson sampling for multi-objective multi-armed bandits problem." Proc. Eur. Symp. Artif. Neural Netw., Comput. Intell. Mach. Learn.. 2015.

# %%
policy = physbo.search.discrete_multi.Policy(test_X=test_X, num_objectives=2)
policy.set_seed(seed)

policy.random_search(max_num_probes=num_random_search, simulator=simu, is_disp=False)
time_start = time.time()
res_TS = policy.bayes_search(
    max_num_probes=num_bayes_search,
    simulator=simu,
    score="TS",
    interval=10,
    num_rand_basis=500,
    is_disp=False,
)
time_TS = time.time() - time_start
print(f"Elapsed time: {time_TS} seconds")

# %% [markdown]
# #### Plotting the Pareto solution

# %%
fig, ax = plt.subplots(figsize=(7, 7))
physbo.search.utility.plot_pareto_front_all(
    res_TS,
    ax=ax,
    steps_end=num_random_search,
    style_common={"marker": "+"},
)
physbo.search.utility.plot_pareto_front_all(
    res_TS,
    ax=ax,
    steps_begin=num_random_search,
    style_common={"marker": "o"},
)
ax.set_xlim(-1, 0)
ax.set_ylim(-1, 0)
ax.set_title("TS")


# %% [markdown]
# #### Volume of dominated region

# %%
VID_TS = res_TS.pareto.volume_in_dominance([-1,-1],[0,0])
VID_TS

# %% [markdown]
# ### Comparison
#
# Let's compare the results of the previous results.

# %%
import pandas as pd

pd.DataFrame({
    "Algorithm": ["HVPI", "EHVI", "TS"],
    "Time": [time_HVPI, time_EHVI, time_TS],
    "Volume of dominated region": [VID_HVPI, VID_EHVI, VID_TS]
})

# %% [markdown] code_folding=[]
# ### Appendix: Full search
#
# In `random_search`, you can easily do a full search by passing the number of all data (`N = test_X.shape[0]`) to `max_num_probes`.  
# Since it takes time to evaluate all data, reduce the number of data in advance.

# %%
test_X_sparse = physbo.search.utility.make_grid(min_X=min_X, max_X=max_X, num_X=21)
simu_sparse = physbo.search.utility.Simulator(test_X_sparse, vlmop2_minus)

policy = physbo.search.discrete_multi.Policy(test_X=test_X_sparse, num_objectives=2)
policy.set_seed(0)

N = test_X_sparse.shape[0]
res_all = policy.random_search(max_num_probes=N, simulator=simu_sparse, is_disp=False)

# %% [markdown]
# #### Plotting the Pareto solution

# %%
fig, ax = plt.subplots(figsize=(7, 7))
physbo.search.utility.plot_pareto_front_all(res_all, ax=ax)

# %% [markdown]
# #### Volume of dominated region

# %%
res_all.pareto.volume_in_dominance([-1,-1],[0,0])
