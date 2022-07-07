import numpy as np
import physbo
import matplotlib.pyplot as plt
import hphi_io as hphi

hphi_cond = {}
hphi_cond["path_hphi"] = "~/HPhi.build/src/HPhi"
hphi_cond["path_input_file"] = "./stan.in"
HPhi_calc = hphi.calc_mag(hphi_cond)

# In
# Create candidate
window_num = 20

J1_lower = 0.0
J1_upper = 2.0

J2_lower = 0.0
J2_upper = 2.0

J3_lower = 0.0
J3_upper = 2.0

X = []

for i in range(window_num + 1):
    for j in range(window_num + 1):
        for k in range(window_num + 1):
            X.append([round(J1_lower + (J1_upper - J1_lower) / window_num * i, 3),
                      round(J2_lower + (J2_upper - J2_lower) / window_num * j, 3),
                      round(J3_lower + (J3_upper - J3_lower) / window_num * k, 3)])

X = np.array(X)

# In

# target magnetization
input_dict = {}
input_dict["J0"] = 1.0
input_dict["J0'"] = 0.5
input_dict["J0''"] = 0.3
energy_list = HPhi_calc.get_energy_by_hphi(input_dict)

magnetic_field = [0.01 * num for num in range(300)]

target = []

for H in magnetic_field:
    target.append(HPhi_calc.get_mag(energy_list, H))

fig = plt.figure(figsize=(10, 6))
plt.plot(magnetic_field, target, '.', label="target")
plt.xlabel("Magnetic field")
plt.ylabel("Magnetization")
plt.legend(loc='lower right')
plt.savefig('Target.png', dpi=150)

X_normalized = physbo.misc.centering(X)


class simulator:

    def __init__(self):
        pass

    def __call__(self, action):
        input_dict = {}
        input_dict["J0"] = X[action][0][0]
        input_dict["J0'"] = X[action][0][1]
        input_dict["J0''"] = X[action][0][2]
        energy_list = HPhi_calc.get_energy_by_hphi(input_dict)

        delta_m = 0.0

        for num in range(300):
            delta_m = delta_m + (HPhi_calc.get_mag(energy_list, magnetic_field[num]) - target[num]) ** 2

        return -delta_m


ind_num = 10

initial_num = 10

step_num = 90

result_BO_TS = []

for i in range(ind_num):
    policy = physbo.search.discrete.policy(test_X=X_normalized)
    policy.set_seed(i)

    res = policy.random_search(max_num_probes=initial_num, simulator=simulator())

    res = policy.bayes_search(max_num_probes=step_num, simulator=simulator(), score='TS',
                              interval=10, num_rand_basis=500)

    best_fx, best_action = res.export_all_sequence_best_fx()

    result_BO_TS.append(-best_fx)

result_BO_EI = []

for i in range(ind_num):
    policy = physbo.search.discrete.policy(test_X=X_normalized)
    policy.set_seed(i)

    res = policy.random_search(max_num_probes=initial_num, simulator=simulator())

    res = policy.bayes_search(max_num_probes=step_num, simulator=simulator(), score='EI',
                              interval=10, num_rand_basis=500)

    best_fx, best_action = res.export_all_sequence_best_fx()

    result_BO_EI.append(-best_fx)

result_BO_PI = []

for i in range(ind_num):
    policy = physbo.search.discrete.policy(test_X=X_normalized)
    policy.set_seed(i)

    res = policy.random_search(max_num_probes=initial_num, simulator=simulator())

    res = policy.bayes_search(max_num_probes=step_num, simulator=simulator(), score='PI',
                              interval=10, num_rand_basis=500)

    best_fx, best_action = res.export_all_sequence_best_fx()

    result_BO_PI.append(-best_fx)

result_random = []

for i in range(ind_num):
    policy = physbo.search.discrete.policy(test_X=X_normalized)
    policy.set_seed(i)

    res = policy.random_search(max_num_probes=initial_num, simulator=simulator())

    res = policy.random_search(max_num_probes=step_num, simulator=simulator())

    best_fx, best_action = res.export_all_sequence_best_fx()

    result_random.append(-best_fx)

data_sizes = np.arange(0, len(result_BO_TS[0]), 1)

fig = plt.figure()
plt.plot(data_sizes, np.mean(result_BO_TS, axis=0), label="TS")
upper = np.mean(result_BO_TS, axis=0) + np.std(result_BO_TS, axis=0)
lower = np.mean(result_BO_TS, axis=0) - np.std(result_BO_TS, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.plot(data_sizes, np.mean(result_BO_EI, axis=0), label="EI")
upper = np.mean(result_BO_EI, axis=0) + np.std(result_BO_EI, axis=0)
lower = np.mean(result_BO_EI, axis=0) - np.std(result_BO_EI, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.plot(data_sizes, np.mean(result_BO_PI, axis=0), label="PI")
upper = np.mean(result_BO_PI, axis=0) + np.std(result_BO_PI, axis=0)
lower = np.mean(result_BO_PI, axis=0) - np.std(result_BO_PI, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.plot(data_sizes, np.mean(result_random, axis=0), label="Random")
upper = np.mean(result_random, axis=0) + np.std(result_random, axis=0)
lower = np.mean(result_random, axis=0) - np.std(result_random, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.legend()
plt.xlabel('step')
plt.ylabel('difference')

plt.savefig('result.pdf')

fig = plt.figure()
plt.plot(data_sizes, np.mean(result_BO_TS, axis=0), label="TS")
upper = np.mean(result_BO_TS, axis=0) + np.std(result_BO_TS, axis=0)
lower = np.mean(result_BO_TS, axis=0) - np.std(result_BO_TS, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.plot(data_sizes, np.mean(result_BO_EI, axis=0), label="EI")
upper = np.mean(result_BO_EI, axis=0) + np.std(result_BO_EI, axis=0)
lower = np.mean(result_BO_EI, axis=0) - np.std(result_BO_EI, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.plot(data_sizes, np.mean(result_BO_PI, axis=0), label="PI")
upper = np.mean(result_BO_PI, axis=0) + np.std(result_BO_PI, axis=0)
lower = np.mean(result_BO_PI, axis=0) - np.std(result_BO_PI, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.plot(data_sizes, np.mean(result_random, axis=0), label="Random")
upper = np.mean(result_random, axis=0) + np.std(result_random, axis=0)
lower = np.mean(result_random, axis=0) - np.std(result_random, axis=0)
plt.fill_between(data_sizes, upper, lower, alpha=0.2)

plt.legend()
plt.xlabel('step')
plt.ylabel('difference')

plt.ylim([0, 200])

plt.savefig('result_narrow.pdf')
