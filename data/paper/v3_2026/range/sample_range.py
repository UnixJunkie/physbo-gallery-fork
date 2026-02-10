# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026- The University of Tokyo
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
PHYSBO range-policy tutorial sample (continuous-space Bayesian optimization)

Based on:
https://issp-center-dev.github.io/PHYSBO/manual/master/ja/notebook/tutorial_range.html
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import physbo

# Output directory for PDF files
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Science-style color palette (colorblind-friendly)
COLORS = {
    "primary": "#0072B2",  # Blue
    "secondary": "#D55E00",  # Vermillion
    "tertiary": "#009E73",  # Green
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
        "mathtext.fontset": "stix",
    }
)

# --- Parameters ---
SEED = 31415
NUM_RANDOM = 10
NUM_BAYES = 40
MIN_X = [-2.0, -2.0]
MAX_X = [2.0, 2.0]


def simulator(x: np.ndarray) -> np.ndarray:
    """
    Objective function: maximize f(x) = -||x||^2 (optimum at x = 0).

    Parameters
    ----------
    x : np.ndarray
        Input array of shape (N, D).

    Returns
    -------
    np.ndarray
        Function values of shape (N,).
    """
    return -np.sum(x**2, axis=1)


def plot_optimization_progress(
    results_dict,
    title=None,
    save_path=None,
):
    """
    Plot optimization progress for multiple methods.

    Parameters
    ----------
    results_dict : dict
        Dictionary with method names as keys and (best_fx, best_X) tuples as values.
    title : str, optional
        Plot title.
    save_path : str, optional
        Path to save the figure.
    """
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="white")

    colors = [COLORS["primary"], COLORS["secondary"], COLORS["tertiary"]]

    for i, (name, (best_fx, _)) in enumerate(results_dict.items()):
        steps = np.arange(1, len(best_fx) + 1)
        ax.plot(
            steps,
            best_fx,
            "o-",
            color=colors[i % len(colors)],
            markersize=5,
            linewidth=1.5,
            label=name,
        )

    ax.set_xlabel("Step")
    ax.set_ylabel("Best $f(x)$")
    if title:
        ax.set_title(title, fontweight="bold")

    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)

    if len(results_dict) > 1:
        ax.legend(framealpha=0.9, edgecolor="none")

    plt.tight_layout()

    if save_path is not None:
        fmt = "pdf" if save_path.endswith(".pdf") else "png"
        plt.savefig(
            save_path,
            format=fmt,
            bbox_inches="tight",
            facecolor="white",
            dpi=150 if fmt == "pdf" else 300,
        )
        file_size = os.path.getsize(save_path) / 1024
        print(f"Figure saved to: {save_path} ({file_size:.1f} KB)")


def plot_objective_function_2d(
    min_X,
    max_X,
    num_grid=101,
    save_path=None,
):
    """
    Plot the 2D objective function as a heatmap.

    Parameters
    ----------
    min_X : list
        Minimum bounds.
    max_X : list
        Maximum bounds.
    num_grid : int
        Number of grid points per dimension.
    save_path : str, optional
        Path to save the figure.
    """
    x1 = np.linspace(min_X[0], max_X[0], num_grid)
    x2 = np.linspace(min_X[1], max_X[1], num_grid)
    X1, X2 = np.meshgrid(x1, x2)
    X_grid = np.c_[X1.ravel(), X2.ravel()]
    Z = simulator(X_grid).reshape(num_grid, num_grid)

    fig, ax = plt.subplots(figsize=(6, 5.5), facecolor="white")

    im = ax.imshow(
        Z,
        origin="lower",
        extent=[min_X[0], max_X[0], min_X[1], max_X[1]],
        cmap="viridis",
        aspect="equal",
        rasterized=True,
    )

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.tick_params(labelsize=11)
    cbar.set_label("$f(x)$", fontsize=12)

    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title("Objective Function: $f(x) = -||x||^2$", fontweight="bold")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(
            save_path,
            format="pdf",
            bbox_inches="tight",
            facecolor="white",
            dpi=150,
        )
        file_size = os.path.getsize(save_path) / 1024
        print(f"Figure saved to: {save_path} ({file_size:.1f} KB)")

def plot_search_points(
    res,
    min_X,
    max_X,
    num_grid=101,
    title=None,
    save_path=None,
):
    """
    Plot searched points on the objective function heatmap.

    Parameters
    ----------
    res : History
        Optimization result history.
    min_X : list
        Minimum bounds.
    max_X : list
        Maximum bounds.
    num_grid : int
        Number of grid points per dimension.
    title : str, optional
        Plot title.
    save_path : str, optional
        Path to save the figure.
    """
    x1 = np.linspace(min_X[0], max_X[0], num_grid)
    x2 = np.linspace(min_X[1], max_X[1], num_grid)
    X1, X2 = np.meshgrid(x1, x2)
    X_grid = np.c_[X1.ravel(), X2.ravel()]
    Z = simulator(X_grid).reshape(num_grid, num_grid)

    fig, ax = plt.subplots(figsize=(6, 5.5), facecolor="white")

    im = ax.imshow(
        Z,
        origin="lower",
        extent=[min_X[0], max_X[0], min_X[1], max_X[1]],
        cmap="viridis",
        aspect="equal",
        rasterized=True,
        alpha=0.8,
    )

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.tick_params(labelsize=11)
    cbar.set_label("$f(x)$", fontsize=12)

    # Plot searched points
    X_searched = res.action_X[: res.total_num_search]
    ax.scatter(
        X_searched[:, 0],
        X_searched[:, 1],
        c=COLORS["secondary"],
        s=50,
        edgecolors="white",
        linewidths=0.5,
        zorder=5,
    )

    # Mark the best point
    best_idx = np.argmax(res.fx[: res.total_num_search])
    ax.scatter(
        X_searched[best_idx, 0],
        X_searched[best_idx, 1],
        c=COLORS["secondary"],
        s=150,
        marker="*",
        edgecolors="white",
        linewidths=0.8,
        zorder=10,
    )

    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    if title:
        ax.set_title(title, fontweight="bold")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(
            save_path,
            format="pdf",
            bbox_inches="tight",
            facecolor="white",
            dpi=150,
        )
        file_size = os.path.getsize(save_path) / 1024
        print(f"Figure saved to: {save_path} ({file_size:.1f} KB)")


def main():
    print("=== Range Policy (Continuous-space Bayesian Optimization) ===\n")

    # Plot objective function
    plot_objective_function_2d(
        min_X=MIN_X,
        max_X=MAX_X,
        save_path=os.path.join(OUTPUT_DIR, "range_objective.pdf"),
    )

    # Run optimization with EI score
    policy = physbo.search.range.Policy(min_X=MIN_X, max_X=MAX_X)
    policy.set_seed(SEED)

    policy.random_search(max_num_probes=NUM_RANDOM, simulator=simulator, is_disp=False)
    res = policy.bayes_search(
        max_num_probes=NUM_BAYES,
        simulator=simulator,
        score="EI",
        is_disp=False,
    )

    best_fx, best_X = res.export_sequence_best_fx()
    print(f"Final best f(x): {best_fx[-1]:.6f}")
    print(f"Final best x   : [{best_X[-1, 0]:.4f}, {best_X[-1, 1]:.4f}]")

    # Plot optimization progress
    plot_optimization_progress(
        results_dict={"EI": (best_fx, best_X)},
        title="Optimization Progress (EI)",
        save_path=os.path.join(OUTPUT_DIR, "range_progress.pdf"),
    )

    # Plot searched points
    plot_search_points(
        res=res,
        min_X=MIN_X,
        max_X=MAX_X,
        title="Searched Points",
        save_path=os.path.join(OUTPUT_DIR, "range_search_points.pdf"),
    )


if __name__ == "__main__":
    main()
