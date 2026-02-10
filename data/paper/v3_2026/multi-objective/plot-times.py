# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026- The University of Tokyo
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Plot execution time vs number of objectives for multi-objective methods."""

import glob
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np


def set_publication_style():
    """Set matplotlib rcParams for publication-quality figures."""
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    plt.rcParams["legend.fontsize"] = 10
    plt.rcParams["figure.figsize"] = (5, 4)
    plt.rcParams["axes.linewidth"] = 1.2
    plt.rcParams["lines.linewidth"] = 2
    plt.rcParams["lines.markersize"] = 7
    plt.rcParams["xtick.major.width"] = 1.2
    plt.rcParams["ytick.major.width"] = 1.2


# Marker and color for each method; shared by all plots so NDS/ParEGO look the same.
METHOD_MARKERS = {"HVPI": "D", "NDS": "o", "ParEGO": "s"}
METHOD_COLORS = {"HVPI": "C2", "NDS": "C0", "ParEGO": "C1"}

# Same axes box size for both figures (left, right, top, bottom in figure coords).
AXES_BOX = dict(left=0.14, right=0.96, bottom=0.14, top=0.90)


def load_benchmark_data(dir_path: str):
    """Load gaussian_N.txt files and return (N_list, method_names, data_dict)."""
    pattern = os.path.join(dir_path, "gaussian_*.txt")
    files = sorted(
        glob.glob(pattern), key=lambda p: int(p.split("_")[-1].replace(".txt", ""))
    )
    if not files:
        raise FileNotFoundError(f"No gaussian_*.txt files in {dir_path}")

    method_names = None
    N_list = []
    # data_dict[method] = list of (N, array of times)
    data_dict = {}

    for path in files:
        basename = os.path.basename(path)
        n_str = basename.replace("gaussian_", "").replace(".txt", "")
        N = int(n_str)
        with open(path) as f:
            header = f.readline().strip().split()
            if method_names is None:
                method_names = header[1:]  # skip "nobj"
                for m in method_names:
                    data_dict[m] = []
            rows = []
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < len(header):
                    continue
                rows.append([float(x) for x in parts[1:]])
            arr = np.array(rows)
            for i, m in enumerate(method_names):
                data_dict[m].append((N, arr[:, i]))

    N_list = sorted(set(k for rec in data_dict[method_names[0]] for k in [rec[0]]))
    return N_list, method_names, data_dict


def main():
    set_publication_style()
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gaussian")
    N_list, method_names, data_dict = load_benchmark_data(data_dir)

    fig, ax = plt.subplots()
    for method in method_names:
        xs = []
        means = []
        stds = []
        for N in N_list:
            recs = [r for r in data_dict[method] if r[0] == N]
            if not recs:
                continue
            times = np.concatenate([r[1] for r in recs])
            mean_t = np.mean(times)
            if mean_t <= 0:
                continue
            xs.append(N)
            means.append(mean_t)
            stds.append(np.std(times) if len(times) > 1 else 0.0)
        ax.errorbar(
            xs,
            means,
            yerr=stds,
            label=method,
            marker=METHOD_MARKERS.get(method, "o"),
            color=METHOD_COLORS.get(method, "C0"),
            capsize=4,
            capthick=1.2,
            markeredgewidth=1.2,
            elinewidth=1.2,
        )

    ax.set_yscale("log")
    ax.set_xlabel("Number of objectives")
    ax.set_ylabel("Execution time (s)")
    ax.legend(frameon=True, edgecolor="0.8")
    ax.set_xticks(N_list)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    fig.subplots_adjust(**AXES_BOX)
    out_path = os.path.join(data_dir, "gaussian_time_vs_nobj.pdf")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.close()

    fig2, ax2 = plt.subplots()
    for method in ["NDS", "ParEGO"]:
        if method not in data_dict:
            continue
        xs = []
        means = []
        stds = []
        for N in N_list:
            recs = [r for r in data_dict[method] if r[0] == N]
            if not recs:
                continue
            times = np.concatenate([r[1] for r in recs])
            mean_t = np.mean(times)
            if mean_t <= 0:
                continue
            xs.append(N)
            means.append(mean_t)
            stds.append(np.std(times) if len(times) > 1 else 0.0)
        ax2.errorbar(
            xs,
            means,
            yerr=stds,
            label=method,
            marker=METHOD_MARKERS[method],
            color=METHOD_COLORS[method],
            capsize=4,
            capthick=1.2,
            markeredgewidth=1.2,
            elinewidth=1.2,
        )
    ax2.set_xlabel("Number of objectives")
    ax2.set_ylabel("Execution time (s)")
    ax2.legend(frameon=True, edgecolor="0.8")
    ax2.set_xticks(N_list)
    ax2.yaxis.set_major_locator(mtick.MultipleLocator(0.1))
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    fig2.subplots_adjust(**AXES_BOX)
    out_path2 = os.path.join(data_dir, "gaussian_time_vs_nobj_NDS_ParEGO.pdf")
    plt.savefig(out_path2, bbox_inches="tight")
    print(f"Saved {out_path2}")
    plt.close()


if __name__ == "__main__":
    main()
