# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026- The University of Tokyo
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
PHYSBO multi-objective "unified" tutorial sample (NDS / ParEGO) based on:
tutorial_multi_unified.pdf  (VLMOP2 and Kita-Yabumoto-Mori-Nishikawa benchmarks)

What this script does:
- VLMOP2: compare HVPI vs NDS vs ParEGO (random + bayes; VID; runtime)
- KYMN (constrained): compare HVPI vs NDS vs ParEGO (random + bayes; VID; runtime)

Prerequisites:
- pip install physbo
"""

import os
import time

import matplotlib.pyplot as plt
import physbo

# Directory where this script exists
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Science-style color palette (colorblind-friendly)
COLORS = {
    "pareto": "#D55E00",  # Vermillion (orange-red)
    "dominated": "#56B4E9",  # Sky blue
    "random": "#999999",  # Gray
}

# Set matplotlib style for publication-quality figures
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 12,
        "axes.linewidth": 1.0,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "xtick.minor.width": 0.8,
        "ytick.minor.width": 0.8,
        "xtick.minor.size": 3,
        "ytick.minor.size": 3,
        "figure.dpi": 150,
        "mathtext.fontset": "stix",  # For math text to match Times
    }
)

SEED = 12345
NUM_RANDOM_SEARCH = 10
NUM_BAYES_SEARCH = 40
GRID_NUM_PER_DIM = 101
INTERVAL = 10


def run_hvpi(
    policy,
    simulator,
    num_random=NUM_RANDOM_SEARCH,
    num_bayes=NUM_BAYES_SEARCH,
    seed=SEED,
):
    policy.set_seed(seed)
    policy.random_search(max_num_probes=num_random, simulator=simulator, is_disp=False)
    t0 = time.time()
    res = policy.bayes_search(
        max_num_probes=num_bayes,
        simulator=simulator,
        score="HVPI",
        interval=INTERVAL,
        is_disp=False,
    )
    elapsed = time.time() - t0
    return res, elapsed


def run_unified(
    policy,
    simulator,
    unify_method,
    num_random=NUM_RANDOM_SEARCH,
    num_bayes=NUM_BAYES_SEARCH,
    seed=SEED,
):
    policy.set_seed(seed)
    policy.random_search(max_num_probes=num_random, simulator=simulator, is_disp=False)
    t0 = time.time()
    res = policy.bayes_search(
        max_num_probes=num_bayes,
        simulator=simulator,
        unify_method=unify_method,
        score="EI",
        interval=INTERVAL,
        is_disp=False,
    )
    elapsed = time.time() - t0
    return res, elapsed


def print_summary(title, time_sec, vid):
    """Print summary of optimization result."""
    if vid is None:
        print(f"{title:10s}  time={time_sec:10.3f} s")
    else:
        print(f"{title:10s}  time={time_sec:10.3f} s   VID={vid}")


def plot_objective_functions(
    test_X,
    obj_values,
    num_grid,
    extent,
    titles=None,
    peaks=None,
    suptitle=None,
    save_path=None,
):
    """
    Plot objective functions as 2D heatmaps.

    Parameters
    ----------
    test_X : np.ndarray
        Grid of candidate points (num_points, 2).
    obj_values : np.ndarray
        Objective function values (num_points, num_objectives).
    num_grid : int
        Number of grid points per dimension.
    extent : list
        [xmin, xmax, ymin, ymax] for the plot.
    titles : list, optional
        Titles for each objective function subplot.
    peaks : list, optional
        List of (x, y) tuples for peak locations to mark with stars.
    suptitle : str, optional
        Overall figure title.
    save_path : str, optional
        Path to save the figure.
    """
    num_objectives = obj_values.shape[1]
    fig, axes = plt.subplots(
        1, num_objectives, figsize=(6 * num_objectives, 5.5), facecolor="white"
    )

    if num_objectives == 1:
        axes = [axes]

    if titles is None:
        titles = [f"Objective {i + 1}" for i in range(num_objectives)]

    # Science-style colormap (viridis is perceptually uniform and colorblind-friendly)
    cmap = "viridis"

    for i, ax in enumerate(axes):
        # Reshape to 2D grid
        z = obj_values[:, i].reshape((num_grid, num_grid))

        # Plot heatmap (rasterized for smaller PDF size)
        im = ax.imshow(
            z,
            origin="lower",
            extent=extent,
            cmap=cmap,
            aspect="auto",
            rasterized=True,  # Important for PDF size
        )

        # Add colorbar
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.ax.tick_params(labelsize=11)

        # Mark peak location if provided
        if peaks is not None and i < len(peaks) and peaks[i] is not None:
            ax.plot(
                peaks[i][0],
                peaks[i][1],
                marker="*",
                markersize=12,
                color="white",
                markeredgecolor="black",
                markeredgewidth=0.5,
            )

        ax.set_title(titles[i], fontweight="bold")
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")

    if suptitle is not None:
        fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=1.02)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(
            save_path,
            format="pdf",
            bbox_inches="tight",
            facecolor="white",
            dpi=150,  # Lower DPI for rasterized elements to reduce file size
        )
        # Check file size
        file_size = os.path.getsize(save_path) / 1024  # KB
        print(f"Figure saved to: {save_path} ({file_size:.1f} KB)")


def plot_comparison(
    results,
    titles,
    vids,
    times,
    suptitle,
    num_random,
    xlim=None,
    ylim=None,
    save_path=None,
):
    """
    Plot comparison of multiple Pareto fronts side by side.

    Parameters
    ----------
    results : list
        List of result histories.
    titles : list
        List of method names.
    vids : list
        List of VID values.
    times : list
        List of elapsed times.
    suptitle : str
        Overall figure title.
    num_random : int
        Number of random search steps.
    xlim : tuple, optional
        X-axis limits for all subplots.
    ylim : tuple, optional
        Y-axis limits for all subplots.
    save_path : str, optional
        Path to save the figure.
    """
    n_methods = len(results)
    fig, axes = plt.subplots(
        1, n_methods, figsize=(4.5 * n_methods, 4.5), facecolor="white"
    )

    if n_methods == 1:
        axes = [axes]

    for ax, res, title, vid, t in zip(axes, results, titles, vids, times):
        physbo.search.utility.plot_pareto_front(
            res,
            ax=ax,
            xlim=xlim,
            ylim=ylim,
            style_pareto_front={
                "color": COLORS["pareto"],
                "marker": "*",
                "edgecolors": "white",
                "alpha": 1.0,
                "s": 120,
            },
            style_dominated={
                "color": COLORS["dominated"],
                "marker": "o",
                "edgecolors": "none",
                "alpha": 0.6,
                "s": 30,
            },
        )

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path is not None:
        # Determine format from extension
        fmt = "pdf" if save_path.endswith(".pdf") else "png"
        plt.savefig(
            save_path,
            format=fmt,
            bbox_inches="tight",
            facecolor="white",
            dpi=150 if fmt == "pdf" else 300,
        )
        file_size = os.path.getsize(save_path) / 1024  # KB
        print(f"Figure saved to: {save_path} ({file_size:.1f} KB)")


def demo(
    sim_fn,
    plot_objectives=True,
    plot_pareto=True,
    calculate_vid=True,
    skip_HVPI=False,
    output_dir=".",
):
    name = sim_fn.name
    nobj = sim_fn.nobj
    print(f"\n=== {name} demo ({nobj} objectives) ===")

    OUTPUT_DIR = os.path.join(SCRIPT_DIR, output_dir)
    if not os.path.exists(OUTPUT_DIR):
        print(f"Creating output directory: {OUTPUT_DIR}")
        os.makedirs(OUTPUT_DIR)

    min_X = sim_fn.min_X
    max_X = sim_fn.max_X

    # Benchmark function and candidate grid
    test_X = physbo.search.utility.make_grid(
        min_X=min_X,
        max_X=max_X,
        num_X=GRID_NUM_PER_DIM,
        constraint=sim_fn.constraint,
    )
    simu = physbo.search.utility.Simulator(test_X=test_X, test_function=sim_fn)
    ref_min = sim_fn.reference_min
    ref_max = sim_fn.reference_max

    # Plot objective functions
    # Calculate objective values for all test points
    if plot_objectives:
        test_X_all = physbo.search.utility.make_grid(
            min_X=min_X, max_X=max_X, num_X=GRID_NUM_PER_DIM
        )
        obj_values = sim_fn(test_X_all)
        plot_objective_functions(
            test_X=test_X,
            obj_values=obj_values,
            num_grid=GRID_NUM_PER_DIM,
            extent=[min_X[0], max_X[0], min_X[1], max_X[1]],
            titles=["Objective 1", "Objective 2"],
            peaks=None,
            suptitle=f"{name}: Objective Functions",
            save_path=os.path.join(OUTPUT_DIR, f"{name}_objectives.pdf"),
        )

    # NDS unified (discrete_unified)
    policy_nds = physbo.search.discrete_unified.Policy(
        test_X=test_X, num_objectives=nobj
    )
    unify_nds = physbo.search.unify.NDS(num_objectives=nobj, rank_max=10)
    res_nds, t_nds = run_unified(policy_nds, simu, unify_nds)
    if calculate_vid:
        vid_nds = res_nds.pareto.volume_in_dominance(ref_min, ref_max)
    else:
        vid_nds = None
    print_summary("NDS", t_nds, vid_nds)

    # ParEGO unified (discrete_unified)
    policy_parego = physbo.search.discrete_unified.Policy(
        test_X=test_X, num_objectives=nobj
    )
    unify_parego = physbo.search.unify.ParEGO(
        num_objectives=nobj,
        weight_sum=0.05,
        weight_max=1.0,
        weights=None,
        weights_discrete=0,
    )
    res_parego, t_parego = run_unified(policy_parego, simu, unify_parego)
    if calculate_vid:
        vid_parego = res_parego.pareto.volume_in_dominance(ref_min, ref_max)
    else:
        vid_parego = None
    print_summary("ParEGO", t_parego, vid_parego)

    if not skip_HVPI:
        # HVPI baseline (discrete_multi)
        policy_hvpi = physbo.search.discrete_multi.Policy(
            test_X=test_X, num_objectives=nobj
        )
        res_hvpi, t_hvpi = run_hvpi(policy_hvpi, simu)
        if calculate_vid:
            vid_hvpi = res_hvpi.pareto.volume_in_dominance(ref_min, ref_max)
        else:
            vid_hvpi = None
        print_summary("HVPI", t_hvpi, vid_hvpi)
    else:
        t_hvpi = 0.0
        vid_hvpi = None

    # Plot Pareto fronts comparison
    if plot_pareto:
        plot_comparison(
            results=[res_hvpi, res_nds, res_parego],
            titles=["HVPI", "NDS", "ParEGO"],
            vids=[vid_hvpi, vid_nds, vid_parego],
            times=[t_hvpi, t_nds, t_parego],
            suptitle=f"{name}: Pareto Front Comparison",
            num_random=NUM_RANDOM_SEARCH,
            xlim=(ref_min[0], ref_max[0]),
            ylim=(ref_min[1], ref_max[1]),
            save_path=os.path.join(OUTPUT_DIR, f"{name}_pareto.pdf"),
        )

    return {
        "hvpi": [t_hvpi, vid_hvpi],
        "nds": [t_nds, vid_nds],
        "parego": [t_parego, vid_parego],
    }
