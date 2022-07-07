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

# pareto solutions

pareto_actions = []

for i in range(len(X)):

    num_strong = 0

    for j in range(len(X)):

        if t1[i] < t1[j] and t2[i] < t2[j]:
            num_strong = num_strong + 1

    if num_strong == 0:
        pareto_actions.append(i)
print("actions of pareto solutions")
print(pareto_actions)
print("number of pareto solutions =", len(pareto_actions))


class simulator:

    def __call__(self, action):
        action_idx = action[0]

        return [[t1[action_idx], t2[action_idx]]]


ind_num = 10

initial_num = 10

step_num = 190

result_BO_EHVI = []
result_BO_EHVI_DR = []

for i in range(ind_num):

    policy = physbo.search.discrete_multi.policy(test_X=X, num_objectives=2)
    policy.set_seed(i)

    res = policy.random_search(max_num_probes=initial_num, simulator=simulator())

    res = policy.bayes_search(max_num_probes=step_num, simulator=simulator(), score='EHVI',
                              interval=10, num_rand_basis=500)

    result_BO_EHVI_DR.append(res.pareto.volume_in_dominance([0, 0], [8, 14]))

    selected_actions = res.chosen_actions[0:res.num_runs]

    selected_fx = res.fx[0:res.num_runs]

    num_pareto = 0

    num_pareto_list = []
    found_pareto_fx = []
    found_no_pareto_fx = []

    for j in range(len(selected_actions)):

        if selected_actions[j] in pareto_actions:
            num_pareto = num_pareto + 1
            found_pareto_fx.append(selected_fx[j])
        else:
            found_no_pareto_fx.append(selected_fx[j])

        num_pareto_list.append(num_pareto)

    result_BO_EHVI.append(num_pareto_list)

    found_pareto_fx = np.array(found_pareto_fx)
    found_no_pareto_fx = np.array(found_no_pareto_fx)

    fig = plt.figure()

    plt.scatter(found_no_pareto_fx[:, 0], found_no_pareto_fx[:, 1], label="others")
    plt.scatter(found_pareto_fx[:, 0], found_pareto_fx[:, 1], label="pareto solutions")

    plt.legend()
    plt.xlabel('bandgap [eV]')
    plt.ylabel('electronic dielectric constants')

    plt.xlim([0.0, 8.0])
    plt.ylim([0.0, 14.0])

    plt.savefig('result_EHVI' + str(int(i)) + '.pdf')

    plt.close()

result_BO_HVPI = []
result_BO_HVPI_DR = []

for i in range(ind_num):

    policy = physbo.search.discrete_multi.policy(test_X=X, num_objectives=2)
    policy.set_seed(i)

    res = policy.random_search(max_num_probes=initial_num, simulator=simulator())

    res = policy.bayes_search(max_num_probes=step_num, simulator=simulator(), score='HVPI',
                              interval=10, num_rand_basis=500)

    result_BO_HVPI_DR.append(res.pareto.volume_in_dominance([0, 0], [8, 14]))

    selected_actions = res.chosen_actions[0:res.num_runs]

    selected_fx = res.fx[0:res.num_runs]

    num_pareto = 0

    num_pareto_list = []
    found_pareto_fx = []
    found_no_pareto_fx = []

    for j in range(len(selected_actions)):

        if selected_actions[j] in pareto_actions:
            num_pareto = num_pareto + 1
            found_pareto_fx.append(selected_fx[j])
        else:
            found_no_pareto_fx.append(selected_fx[j])

        num_pareto_list.append(num_pareto)

    result_BO_HVPI.append(num_pareto_list)

    found_pareto_fx = np.array(found_pareto_fx)
    found_no_pareto_fx = np.array(found_no_pareto_fx)

    fig = plt.figure()

    plt.scatter(found_no_pareto_fx[:, 0], found_no_pareto_fx[:, 1], label="others")
    plt.scatter(found_pareto_fx[:, 0], found_pareto_fx[:, 1], label="pareto solutions")

    plt.legend()
    plt.xlabel('bandgap [eV]')
    plt.ylabel('electronic dielectric constants')

    plt.xlim([0.0, 8.0])
    plt.ylim([0.0, 14.0])

    plt.savefig('result_HVPI' + str(int(i)) + '.pdf')

    plt.close()

result_BO_TS = []
result_BO_TS_DR = []

for i in range(ind_num):

    policy = physbo.search.discrete_multi.policy(test_X=X, num_objectives=2)
    policy.set_seed(i)

    res = policy.random_search(max_num_probes=initial_num, simulator=simulator())

    res = policy.bayes_search(max_num_probes=step_num, simulator=simulator(), score='TS',
                              interval=10, num_rand_basis=500)

    result_BO_TS_DR.append(res.pareto.volume_in_dominance([0, 0], [8, 14]))

    selected_actions = res.chosen_actions[0:res.num_runs]

    selected_fx = res.fx[0:res.num_runs]

    num_pareto = 0

    num_pareto_list = []
    found_pareto_fx = []
    found_no_pareto_fx = []

    for j in range(len(selected_actions)):

        if selected_actions[j] in pareto_actions:
            num_pareto = num_pareto + 1
            found_pareto_fx.append(selected_fx[j])
        else:
            found_no_pareto_fx.append(selected_fx[j])

        num_pareto_list.append(num_pareto)

    result_BO_TS.append(num_pareto_list)

    found_pareto_fx = np.array(found_pareto_fx)
    found_no_pareto_fx = np.array(found_no_pareto_fx)

    fig = plt.figure()

    plt.scatter(found_no_pareto_fx[:, 0], found_no_pareto_fx[:, 1], label="others")
    plt.scatter(found_pareto_fx[:, 0], found_pareto_fx[:, 1], label="pareto solutions")

    plt.legend()
    plt.xlabel('bandgap [eV]')
    plt.ylabel('electronic dielectric constants')

    plt.xlim([0.0, 8.0])
    plt.ylim([0.0, 14.0])

    plt.savefig('result_TS' + str(int(i)) + '.pdf')

    plt.close()

result_BO_random = []
result_BO_random_DR = []

for i in range(ind_num):

    policy = physbo.search.discrete_multi.policy(test_X=X, num_objectives=2)
    policy.set_seed(i)

    res = policy.random_search(max_num_probes=initial_num, simulator=simulator())

    res = policy.random_search(max_num_probes=step_num, simulator=simulator())

    result_BO_random_DR.append(res.pareto.volume_in_dominance([0, 0], [8, 14]))

    selected_actions = res.chosen_actions[0:res.num_runs]

    selected_fx = res.fx[0:res.num_runs]

    num_pareto = 0

    num_pareto_list = []
    found_pareto_fx = []
    found_no_pareto_fx = []

    for j in range(len(selected_actions)):

        if selected_actions[j] in pareto_actions:
            num_pareto = num_pareto + 1
            found_pareto_fx.append(selected_fx[j])
        else:
            found_no_pareto_fx.append(selected_fx[j])

        num_pareto_list.append(num_pareto)

    result_BO_random.append(num_pareto_list)

    found_pareto_fx = np.array(found_pareto_fx)
    found_no_pareto_fx = np.array(found_no_pareto_fx)

    fig = plt.figure()

    plt.scatter(found_no_pareto_fx[:, 0], found_no_pareto_fx[:, 1], label="others")
    plt.scatter(found_pareto_fx[:, 0], found_pareto_fx[:, 1], label="pareto solutions")

    plt.legend()
    plt.xlabel('bandgap [eV]')
    plt.ylabel('electronic dielectric constants')

    plt.xlim([0.0, 8.0])
    plt.ylim([0.0, 14.0])

    plt.savefig('result_random' + str(int(i)) + '.pdf')

    plt.close()

data_sizes = np.arange(0, len(result_BO_HVPI[0]), 1)

fig = plt.figure()

plt.plot(data_sizes, np.mean(result_BO_TS, axis=0), label="TS")
upper = np.mean(result_BO_TS, axis=0) + np.std(result_BO_TS, axis=0)
lower = np.mean(result_BO_TS, axis=0) - np.std(result_BO_TS, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.plot(data_sizes, np.mean(result_BO_EHVI, axis=0), label="EHVI")
upper = np.mean(result_BO_EHVI, axis=0) + np.std(result_BO_EHVI, axis=0)
lower = np.mean(result_BO_EHVI, axis=0) - np.std(result_BO_EHVI, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.plot(data_sizes, np.mean(result_BO_HVPI, axis=0), label="HVPI")
upper = np.mean(result_BO_HVPI, axis=0) + np.std(result_BO_HVPI, axis=0)
lower = np.mean(result_BO_HVPI, axis=0) - np.std(result_BO_HVPI, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.plot(data_sizes, np.mean(result_BO_random, axis=0), label="random")
upper = np.mean(result_BO_random, axis=0) + np.std(result_BO_random, axis=0)
lower = np.mean(result_BO_random, axis=0) - np.std(result_BO_random, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.legend()
plt.xlabel('step')
plt.ylabel('bandgap [eV]')

plt.savefig('result.pdf')

print("dominated region values")
print("TS = ", np.mean(result_BO_TS_DR), np.std(result_BO_TS_DR))
print("EHVI = ", np.mean(result_BO_EHVI_DR), np.std(result_BO_EHVI_DR))
print("HVPI = ", np.mean(result_BO_HVPI_DR), np.std(result_BO_HVPI_DR))
print("Random = ", np.mean(result_BO_random_DR), np.std(result_BO_random_DR))

all_list = []

for i in range(len(result_BO_TS_DR)):
    all_list.append([1, result_BO_TS_DR[i]])

for i in range(len(result_BO_EHVI_DR)):
    all_list.append([2, result_BO_EHVI_DR[i]])

for i in range(len(result_BO_HVPI_DR)):
    all_list.append([3, result_BO_HVPI_DR[i]])

for i in range(len(result_BO_random_DR)):
    all_list.append([4, result_BO_random_DR[i]])

print(all_list)

import seaborn as sns
import pandas as pd

df = pd.DataFrame(data=all_list, columns=['rank', 'H(x)'])

ax = sns.violinplot(x="rank", y="H(x)", data=df)

plt.savefig('violin.pdf')
