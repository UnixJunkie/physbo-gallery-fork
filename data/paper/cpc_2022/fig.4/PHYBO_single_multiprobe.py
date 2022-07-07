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
        values = []

        for i in range(len(action)):
            values.append(t2[action[i]])

        return np.array(values)


ind_num = 10

initial_num = 10

step_num = 190

result_BO_TS = []

for i in range(ind_num):
    policy = physbo.search.discrete.policy(test_X=X)

    policy.set_seed(i)

    fx_list = []
    x_list = []
    res = policy.random_search(max_num_probes=initial_num, num_search_each_probe=1, simulator=simulator())

    res = policy.bayes_search(max_num_probes=step_num, num_search_each_probe=1, simulator=simulator(), score='TS',
                              interval=10, num_rand_basis=500)

    best_fx, best_action = res.export_all_sequence_best_fx()

    result_BO_TS.append(best_fx)

result_BO_TS1 = []

for i in range(ind_num):
    policy = physbo.search.discrete.policy(test_X=X)

    policy.set_seed(i)

    fx_list = []
    x_list = []
    res = policy.random_search(max_num_probes=initial_num, num_search_each_probe=1, simulator=simulator())

    res = policy.bayes_search(max_num_probes=int(step_num), num_search_each_probe=2, simulator=simulator(), score='TS',
                              interval=10, num_rand_basis=500)

    best_fx, best_action = res.export_all_sequence_best_fx()

    result_BO_TS1.append(best_fx)

result_BO_TS2 = []

for i in range(ind_num):
    policy = physbo.search.discrete.policy(test_X=X)

    policy.set_seed(i)

    fx_list = []
    x_list = []
    res = policy.random_search(max_num_probes=initial_num, num_search_each_probe=1, simulator=simulator())

    res = policy.bayes_search(max_num_probes=int(step_num), num_search_each_probe=5, simulator=simulator(), score='TS',
                              interval=10, num_rand_basis=500)

    best_fx, best_action = res.export_all_sequence_best_fx()

    result_BO_TS2.append(best_fx)

result_BO_TS3 = []

for i in range(ind_num):
    policy = physbo.search.discrete.policy(test_X=X)

    policy.set_seed(i)

    fx_list = []
    x_list = []
    res = policy.random_search(max_num_probes=initial_num, num_search_each_probe=1, simulator=simulator())

    res = policy.bayes_search(max_num_probes=100, num_search_each_probe=10, simulator=simulator(), score='TS',
                              interval=10, num_rand_basis=500)

    best_fx, best_action = res.export_all_sequence_best_fx()

    result_BO_TS3.append(best_fx)

result_random = []

for i in range(ind_num):
    policy = physbo.search.discrete.policy(test_X=X)

    policy.set_seed(i)

    fx_list = []
    x_list = []
    res = policy.random_search(max_num_probes=initial_num, simulator=simulator())

    res = policy.random_search(max_num_probes=step_num, simulator=simulator())

    best_fx, best_action = res.export_all_sequence_best_fx()

    result_random.append(best_fx)

fig = plt.figure()
data_sizes = np.arange(0, len(result_BO_TS[0]), 1)
plt.plot(data_sizes, np.mean(result_BO_TS, axis=0), label="each probe = 1", color="tab:blue")
upper = np.mean(result_BO_TS, axis=0) + np.std(result_BO_TS, axis=0)
lower = np.mean(result_BO_TS, axis=0) - np.std(result_BO_TS, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2, color="tab:blue")

data_sizes = np.arange(0, len(result_BO_TS1[0]), 1)
plt.plot(data_sizes, np.mean(result_BO_TS1, axis=0), label="each_probe = 2", color="tab:purple")
upper = np.mean(result_BO_TS1, axis=0) + np.std(result_BO_TS1, axis=0)
lower = np.mean(result_BO_TS1, axis=0) - np.std(result_BO_TS1, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2, color="tab:purple")

data_sizes = np.arange(0, len(result_BO_TS2[0]), 1)
plt.plot(data_sizes, np.mean(result_BO_TS2, axis=0), label="each probe = 5", color="tab:brown")
upper = np.mean(result_BO_TS2, axis=0) + np.std(result_BO_TS2, axis=0)
lower = np.mean(result_BO_TS2, axis=0) - np.std(result_BO_TS2, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2, color="tab:brown")

data_sizes = np.arange(0, len(result_BO_TS3[0]), 1)
plt.plot(data_sizes, np.mean(result_BO_TS3, axis=0), label="each probe = 10", color="tab:pink")
upper = np.mean(result_BO_TS3, axis=0) + np.std(result_BO_TS3, axis=0)
lower = np.mean(result_BO_TS3, axis=0) - np.std(result_BO_TS3, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2, color="tab:pink")

data_sizes = np.arange(0, len(result_random[0]), 1)
plt.plot(data_sizes, np.mean(result_random, axis=0), label="Random", color="tab:red")
upper = np.mean(result_random, axis=0) + np.std(result_random, axis=0)
lower = np.mean(result_random, axis=0) - np.std(result_random, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2, color="tab:red")

plt.legend()
plt.xlabel('step')
plt.ylabel('bandgap [eV]')

plt.xlim([0.0, 200.0])

plt.savefig('result.pdf')

fig = plt.figure()
data_sizes = np.arange(0, len(result_BO_TS[0]), 1)
plt.plot(data_sizes, np.mean(result_BO_TS, axis=0), label="each probe = 1", color="tab:blue")
upper = np.mean(result_BO_TS, axis=0) + np.std(result_BO_TS, axis=0)
lower = np.mean(result_BO_TS, axis=0) - np.std(result_BO_TS, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2, color="tab:blue")

data_sizes = np.arange(0.0, len(result_BO_TS1[0]) / 2, 1 / 2)
plt.plot(data_sizes, np.mean(result_BO_TS1, axis=0), label="each_probe = 2", color="tab:purple")
upper = np.mean(result_BO_TS1, axis=0) + np.std(result_BO_TS1, axis=0)
lower = np.mean(result_BO_TS1, axis=0) - np.std(result_BO_TS1, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2, color="tab:purple")

data_sizes = np.arange(0.0, len(result_BO_TS2[0]) / 5, 1 / 5)
plt.plot(data_sizes, np.mean(result_BO_TS2, axis=0), label="each probe = 5", color="tab:brown")
upper = np.mean(result_BO_TS2, axis=0) + np.std(result_BO_TS2, axis=0)
lower = np.mean(result_BO_TS2, axis=0) - np.std(result_BO_TS2, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2, color="tab:brown")

data_sizes = np.arange(0.0, len(result_BO_TS3[0]) / 10, 1 / 10)
plt.plot(data_sizes, np.mean(result_BO_TS3, axis=0), label="each probe = 10", color="tab:pink")
upper = np.mean(result_BO_TS3, axis=0) + np.std(result_BO_TS3, axis=0)
lower = np.mean(result_BO_TS3, axis=0) - np.std(result_BO_TS3, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2, color="tab:pink")

data_sizes = np.arange(0, len(result_random[0]), 1)
plt.plot(data_sizes, np.mean(result_random, axis=0), label="Random", color="tab:red")
upper = np.mean(result_random, axis=0) + np.std(result_random, axis=0)
lower = np.mean(result_random, axis=0) - np.std(result_random, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2, color="tab:red")

plt.legend()
plt.xlabel('step')
plt.ylabel('bandgap [eV]')

plt.xlim([0.0, 200.0])

plt.savefig('result_biased.pdf')
