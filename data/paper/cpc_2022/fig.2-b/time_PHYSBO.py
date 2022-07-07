import numpy as np
import physbo
import time
import random
from mpi4py import MPI

ind_num = 1

num_rand_basis = 5000

time_data_TS = []

for i in range(ind_num):
    training_num = 1000

    window_num = 5000 * (i + 1) + training_num

    # In
    # Create candidate
    x_max = 2.0
    x_min = -2.0

    X = np.linspace(x_min, x_max, window_num).reshape(window_num, 1)


    class simulator:

        def __call__(self, action):
            action_idx = action[0]
            x = X[action_idx][0]
            fx = random.random()
            return -fx


    # Set policy
    policy = physbo.search.discrete.policy(test_X=X, comm=MPI.COMM_WORLD)

    # Set a value of seed
    policy.set_seed(0)

    res = policy.random_search(max_num_probes=training_num, simulator=simulator())

    start = time.time()
    res = policy.bayes_search(max_num_probes=200, simulator=simulator(), score='TS',
                              interval=50, num_rand_basis=num_rand_basis)
    elapsed_time = time.time() - start

    time_data_TS.append([training_num, elapsed_time])

    print(training_num, elapsed_time)

time_data_EI = []

for i in range(ind_num):
    training_num = 1000

    window_num = 5000 * (i + 1) + training_num

    # In
    # Create candidate
    x_max = 2.0
    x_min = -2.0

    X = np.linspace(x_min, x_max, window_num).reshape(window_num, 1)


    class simulator:

        def __call__(self, action):
            action_idx = action[0]
            x = X[action_idx][0]
            fx = random.random()
            return -fx


    # Set policy
    policy = physbo.search.discrete.policy(test_X=X, comm=MPI.COMM_WORLD)

    # Set a value of seed
    policy.set_seed(0)

    res = policy.random_search(max_num_probes=training_num, simulator=simulator())

    start = time.time()
    res = policy.bayes_search(max_num_probes=200, simulator=simulator(), score='EI',
                              interval=50, num_rand_basis=num_rand_basis)
    elapsed_time = time.time() - start

    time_data_EI.append([training_num, elapsed_time])

    print(training_num, elapsed_time)

time_data_PI = []

for i in range(ind_num):
    training_num = 1000

    window_num = 5000 * (i + 1) + training_num

    # In
    # Create candidate
    x_max = 2.0
    x_min = -2.0

    X = np.linspace(x_min, x_max, window_num).reshape(window_num, 1)


    class simulator:

        def __call__(self, action):
            action_idx = action[0]
            x = X[action_idx][0]
            fx = random.random()
            return -fx


    # Set policy
    policy = physbo.search.discrete.policy(test_X=X, comm=MPI.COMM_WORLD)

    # Set a value of seed
    policy.set_seed(0)

    res = policy.random_search(max_num_probes=training_num, simulator=simulator())

    start = time.time()
    res = policy.bayes_search(max_num_probes=200, simulator=simulator(), score='PI',
                              interval=50, num_rand_basis=num_rand_basis)
    elapsed_time = time.time() - start

    time_data_PI.append([training_num, elapsed_time])

    print(training_num, elapsed_time)

print("TS")
for i in range(len(time_data_TS)):
    print(time_data_TS[i][0], time_data_TS[i][1])

print("EI")
for i in range(len(time_data_EI)):
    print(time_data_EI[i][0], time_data_EI[i][1])

print("PI")
for i in range(len(time_data_PI)):
    print(time_data_PI[i][0], time_data_PI[i][1])
