import physbo
import numpy as np
import matplotlib.pyplot as plt


def load_data():
    A = np.asarray(np.loadtxt('descriptor.csv', skiprows=0, delimiter=','))
    X = A[:, 0:-3]
    t1 = A[:, -3]
    t2 = A[:, -2]
    t3 = A[:, -1]
    return X, t1, t2, t3


X, t1, t2, t3 = load_data()


def new_centering(A, B):
    stdA = np.std(A, 0)
    indexA = np.where(stdA > 10 ** -8)
    return (B[:, indexA[0]] - np.mean(A[:, indexA[0]], 0)) / stdA[indexA[0]]


print("total descriptors")
print(len(X[0]))

X = new_centering(X, X)

print("use descriptors")
print(len(X[0]))


class simulator:

    def __call__(self, action):
        action_idx = action[0]

        return t2[action_idx]


ind_num = 10

initial_num = 10

step_num = 140

result_BO_TS = []

for i in range(ind_num):
    policy = physbo.search.discrete.policy(test_X=X)

    policy.set_seed(i)

    fx_list = []
    x_list = []
    res = policy.random_search(max_num_probes=initial_num, simulator=simulator())

    res = policy.bayes_search(max_num_probes=step_num, simulator=simulator(), score='TS',
                              interval=10, num_rand_basis=100)

    best_fx, best_action = res.export_all_sequence_best_fx()

    result_BO_TS.append(best_fx)

result_BO_EI = []

for i in range(ind_num):
    policy = physbo.search.discrete.policy(test_X=X)

    policy.set_seed(i)

    fx_list = []
    x_list = []
    res = policy.random_search(max_num_probes=initial_num, simulator=simulator())

    res = policy.bayes_search(max_num_probes=step_num, simulator=simulator(), score='TS',
                              interval=10, num_rand_basis=1000)

    best_fx, best_action = res.export_all_sequence_best_fx()

    result_BO_EI.append(best_fx)

result_BO_PI = []

for i in range(ind_num):
    policy = physbo.search.discrete.policy(test_X=X)

    policy.set_seed(i)

    fx_list = []
    x_list = []
    res = policy.random_search(max_num_probes=initial_num, simulator=simulator())

    res = policy.bayes_search(max_num_probes=step_num, simulator=simulator(), score='TS',
                              interval=10, num_rand_basis=10000)

    best_fx, best_action = res.export_all_sequence_best_fx()

    result_BO_PI.append(best_fx)

result_random = []

for i in range(ind_num):
    policy = physbo.search.discrete.policy(test_X=X)

    policy.set_seed(i)

    fx_list = []
    x_list = []
    res = policy.random_search(max_num_probes=initial_num, simulator=simulator())

    res = policy.bayes_search(max_num_probes=step_num, simulator=simulator(), score='TS',
                              interval=10, num_rand_basis=0)

    best_fx, best_action = res.export_all_sequence_best_fx()

    result_random.append(best_fx)

data_sizes = np.arange(0, len(result_BO_TS[0]), 1)

fig = plt.figure()
plt.plot(data_sizes, np.mean(result_BO_TS, axis=0), label="num_rand_basis = 100")
upper = np.mean(result_BO_TS, axis=0) + np.std(result_BO_TS, axis=0)
lower = np.mean(result_BO_TS, axis=0) - np.std(result_BO_TS, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.plot(data_sizes, np.mean(result_BO_EI, axis=0), label="num_rand_basis = 1000")
upper = np.mean(result_BO_EI, axis=0) + np.std(result_BO_EI, axis=0)
lower = np.mean(result_BO_EI, axis=0) - np.std(result_BO_EI, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.plot(data_sizes, np.mean(result_BO_PI, axis=0), label="num_rand_basis = 10000")
upper = np.mean(result_BO_PI, axis=0) + np.std(result_BO_PI, axis=0)
lower = np.mean(result_BO_PI, axis=0) - np.std(result_BO_PI, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.plot(data_sizes, np.mean(result_random, axis=0), label="num_rand_basis = 0")
upper = np.mean(result_random, axis=0) + np.std(result_random, axis=0)
lower = np.mean(result_random, axis=0) - np.std(result_random, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.legend()
plt.xlabel('step')
plt.ylabel('bandgap [eV]')

plt.savefig('result.pdf')
