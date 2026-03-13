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

# %% [markdown] pycharm={"name": "#%% md\n"}
# # Gaussian process
#
# PHYSBO performs Bayesian optimization while running Gaussian process regression.
#
# Therefore, it is possible to run Gaussian process regression given training data, and to predict test data using the trained model.
#
# In this section, the procedure is introduced.

# %%
import numpy as np
import matplotlib.pyplot as plt
import physbo


# %% [markdown]
# ## Preparation of search candidate data
#
# In this tutorial, the problem of finding a stable interface structure for Cu is used as an example. The values that have already been evaluated are used, although the evaluation of the objective function, i.e., the structural relaxation calculation, actually takes on the order of several hours per calculation. For more information on the problem setup, please refer to the following references
#
# - S. Kiyohara, H. Oda, K. Tsuda and T. Mizoguchi, “Acceleration of stable interface structure searching using a kriging approach”, Jpn. J. Appl. Phys. 55, 045502 (2016).
#
#
# Save the dataset file [s5-210.csv](https://raw.githubusercontent.com/issp-center-dev/PHYSBO/master/examples/grain_bound/data/s5-210.csv) and load dataset from this file as the following:

# %% pycharm={"name": "#%%\n"}
def load_data():
    A = np.asarray(np.loadtxt("s5-210.csv", skiprows=1, delimiter=","))
    X = A[:, 0:3]
    t = -A[:, 3]
    return X, t


X, t = load_data()
X = physbo.misc.centering(X)

# %% [markdown] pycharm={"name": "#%% md\n"}
# ## Defining training data
#
# A randomly selected 10% of the target data will be used as training data, and another randomly selected 10% will be used as test data.

# %% pycharm={"name": "#%%\n"}
np.random.seed(12345)
N = len(t)
Ntrain = int(N * 0.1)
Ntest = min(int(N * 0.1), N - Ntrain)

id_all = np.random.choice(N, N, replace=False)
id_train = id_all[0:Ntrain]
id_test = id_all[Ntrain : Ntrain + Ntest]

X_train = X[id_train]
X_test = X[id_test]

t_train = t[id_train]
t_test = t[id_test]

print("Ntrain =", Ntrain)
print("Ntest =", Ntest)

# %% [markdown] pycharm={"name": "#%% md\n"}
# ## Learning and Prediction of Gaussian Processes
#
# The following process is used to learn the Gaussian process and predict the test data.
#
# 1. Generate a model of the Gaussian process
#
# 2. The model is trained using X_train (parameters of the training data) and t_train (objective function value of the training data).
#
# 3. Run predictions on the test data (X_test) using the trained model.
#
# Definition of covariance (Gaussian)

# %% pycharm={"name": "#%%\n"}
cov = physbo.gp.cov.Gauss(X_train.shape[1], ard=False)

# %% [markdown] pycharm={"name": "#%% md\n"}
# Definition of mean value

# %% pycharm={"name": "#%%\n"}
mean = physbo.gp.mean.Const()

# %% [markdown] pycharm={"name": "#%% md\n"}
# Definition of likelihood function (Gaussian)

# %% pycharm={"name": "#%%\n"}
lik = physbo.gp.lik.Gauss()

# %% [markdown] pycharm={"name": "#%% md\n"}
# Generation of a Gaussian Process Model

# %% pycharm={"name": "#%%\n"}
gp = physbo.gp.Model(lik=lik, mean=mean, cov=cov)
config = physbo.misc.SetConfig()

# %% [markdown] pycharm={"name": "#%% md\n"}
# Learning a Gaussian process model.

# %% pycharm={"name": "#%%\n"}
gp.fit(X_train, t_train, config)

# %% [markdown] pycharm={"name": "#%% md\n"}
# Output the parameters in the learned Gaussian process.

# %% pycharm={"name": "#%%\n"}
gp.print_params()

# %% [markdown] pycharm={"name": "#%% md\n"}
# Calculating the mean (predicted value) and variance of the test data

# %% pycharm={"name": "#%%\n"}
gp.prepare(X_train, t_train)
fmean = gp.get_post_fmean(X_train, X_test)
fcov = gp.get_post_fcov(X_train, X_test)

# %% [markdown] pycharm={"name": "#%% md\n"}
# Results of prediction

# %% pycharm={"name": "#%%\n"}
fmean

# %% [markdown] pycharm={"name": "#%% md\n"}
# Results of covariance

# %% pycharm={"name": "#%%\n"}
fcov

# %% [markdown] pycharm={"name": "#%% md\n"}
# Output mean square error of prediction

# %% pycharm={"name": "#%%\n"}
np.mean((fmean - t_test) ** 2)

# %% [markdown]
# A simple metric to investigate how important each feature is in the obtained regression model is permutation importance (PI).
# In PHYSBO, this can be calculated using the get_permutation_importance function.

# %%
pi_mean, pi_std = gp.get_permutation_importance(X_train, t_train, n_perm=100)

# %%
features = list(range(len(pi_mean)))

plt.figure(figsize=(8, 5))
plt.barh(
    features,
    pi_mean,
    xerr=pi_std,
)
plt.gca().invert_yaxis()
plt.yticks(features)
plt.xlabel("Permutation Importance")
plt.ylabel("Feature")
plt.tight_layout()
# print("save permutation_importance.pdf")
# plt.savefig("permutation_importance.pdf")

# %% [markdown]
# In this graph, the bar chart represents the mean value of the permutation importance (PI), while the line segments indicate the standard deviation. From this, we can interpret that features 1 and 2 appear to be more important compared to feature 0.
#
# Not only gp.model, but policy also has the get_permutation_importance function.
# The usage is policy.get_permutation_importance(n_perm).
# In the case of policy, PI is calculated based on the stored training data, so unlike model, there is no need to pass the data again.

# %% [markdown] pycharm={"name": "#%% md\n"}
# ##  Prediction by trained models
#
# Read the parameters of the trained model as gp_params and make predictions using them.
#
# By storing gp_params and training data (X_train, t_train), prediction by the trained model is possible.

# %% [markdown] pycharm={"name": "#%% md\n"}
# Prepare the learned parameters (must be done immediately after learning)

# %% pycharm={"name": "#%%\n"}
# Prepare the learned parameters as a 1D array
gp_params = np.append(
    np.append(gp.lik.params, gp.prior.mean.params), gp.prior.cov.params
)

gp_params

# %% [markdown] pycharm={"name": "#%% md\n"}
# Prepare a model similar to the one used for training as gp

# %% pycharm={"name": "#%%\n"}
# Definition of covariance (Gaussian)
cov = physbo.gp.cov.Gauss(X_train.shape[1], ard=False)

# Definition of mean value
mean = physbo.gp.mean.Const()

# Definition of likelihood function (Gaussian)
lik = physbo.gp.lik.Gauss()

# Generation of a Gaussian Process Model
gp = physbo.gp.Model(lik=lik, mean=mean, cov=cov)


# %% [markdown] pycharm={"name": "#%% md\n"}
# Prepare a model similar to the one used for training as gp

# %% pycharm={"name": "#%%\n"}
# Input learned parameters into the Gaussian process.
gp.set_params(gp_params)

# Calculate the mean (predicted value) and variance of the test data
gp.prepare(X_train, t_train)
fmean = gp.get_post_fmean(X_train, X_test)
fcov = gp.get_post_fcov(X_train, X_test)

# %% [markdown] pycharm={"name": "#%% md\n"}
# Results of prediction

# %% pycharm={"name": "#%%\n"}
fmean

# %% [markdown] pycharm={"name": "#%% md\n"}
# Results of covariance

# %% pycharm={"name": "#%%\n"}
fcov

# %% [markdown] pycharm={"name": "#%% md\n"}
# Output mean square error of prediction

# %% pycharm={"name": "#%%\n"}
np.mean((fmean - t_test) ** 2)

# %% [markdown]
# ## Bayesian linear regression with random feature map
#
# PHYSBO also provides Bayesian linear model with random feature map for acceleration of prediction (for details, see [Algorithm](../algorithm.html)).
# It is convenient to construct Bayesian linear model `blm` from trained Gaussian process model `gp`.

# %%
# number of random features
M = 100

# Define blm model from gp
blm = gp.export_blm(M)

# Initializes model by using the first training dataset
blm.prepare(X_train, t_train)

# %% [markdown]
# Calculates posterior mean of weights

# %%
blm.get_post_params_mean()

# %% [markdown]
# Calculates posterior mean of model (function)

# %%
blm.get_post_fmean(X_test)

# %% [markdown]
# Draws samples of weights

# %%
blm.sampling(N)

# %% [markdown]
# Draws samples from model

# %%
blm.predict_sampling(X_test)

# %% [markdown]
# Calculates posterior covariance of model

# %%
blm.get_post_fcov(X_test)

# %% [markdown]
# Calculate the permutation importance using `get_permutation_importance` function.

# %%
import matplotlib.pyplot as plt

pi_mean, pi_std = blm.get_permutation_importance(X_train, t_train, n_perm=100)
features = list(range(len(pi_mean)))

plt.figure(figsize=(8, 5))
plt.barh(
    features,
    pi_mean,
    xerr=pi_std,
)
plt.gca().invert_yaxis()
plt.yticks(features)
plt.xlabel("Permutation Importance")
plt.ylabel("Feature")
plt.tight_layout()

# %% [markdown]
# ## Notes
#
# In this tutorial, we made predictions using the same $X$ values that were registered beforehand.
# If you wish to make predictions for new parameters $X_\text{new}$ that are not included in $X$ using the trained model,
# you should first compute the mean ($X_\text{mean}$) and standard deviation ($X_\text{std}$) of the training data $X$,
# and then transform your new data as follows:
#
# $X_\text{new} = (X_\text{new} - X_\text{mean}) / X_\text{std}$
#
# This transformation allows your model to make accurate predictions for $X_\text{new}$.
# Also, note that the data you pass should be in the form of an ndarray.
# Therefore, if $X_\text{new}$ is a single data point, it needs to be converted beforehand.
# For example, if $X_\text{new}$ is a scalar value, you should convert it as:
# `X_new = np.array(X_new).reshape(1)`
# or in a similar way before passing it to the model.
