# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
PHYSBO multi-objective "unified" tutorial sample (NDS / ParEGO) based on:
tutorial_multi_unified.pdf  (VLMOP2 and Kita-Yabumoto-Mori-Nishikawa benchmarks)

What this script does:
- Gaussian functions: compare HVPI vs NDS vs ParEGO (random + bayes; VID; runtime)

Prerequisites:
- pip install physbo
"""

import numpy as np
import os
import physbo
import multi

def main(nobj=2, ntrials=10):
    output_dir = os.path.join(multi.SCRIPT_DIR, "gaussian")
    if not os.path.exists(output_dir):
        print(f"Creating output directory: {output_dir}")
        os.makedirs(output_dir)

    t_hvpi = []
    t_nds = []
    t_parego = []

    np.random.seed(12345)
    thetas_all = np.random.rand(ntrials, nobj) * 2 * np.pi
    widths_all = np.random.rand(ntrials, nobj) * 0.5 + 0.5

    filename = os.path.join(output_dir, f"gaussian_{nobj}.txt")
    with open(filename, "w") as f:
        f.write("nobj HVPI NDS ParEGO\n")

    for i in range(ntrials):
        centers = np.zeros((nobj, 2))
        thetas = thetas_all[i, :]
        centers[:, 0] = np.cos(thetas)
        centers[:, 1] = np.sin(thetas)

        results = multi.demo(
            physbo.test_functions.multi_objective.Gaussian(
                centers=centers, widths=widths_all[i, :]
            ),
            calculate_vid=False,
            plot_objectives=False,
            plot_pareto=False,
            skip_HVPI=nobj > 4,
        )

        t_hvpi.append(results["hvpi"][0])
        t_nds.append(results["nds"][0])
        t_parego.append(results["parego"][0])

        with open(filename, "a") as f:
            f.write(f"{nobj} {t_hvpi[i]} {t_nds[i]} {t_parego[i]}\n")

    print(f"HVPI: {np.mean(t_hvpi)}, {np.std(t_hvpi)}")
    print(f"NDS: {np.mean(t_nds)}, {np.std(t_nds)}")
    print(f"ParEGO: {np.mean(t_parego)}, {np.std(t_parego)}")


if __name__ == "__main__":
    import sys

    nobj = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    ntrials = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    main(nobj, ntrials)
