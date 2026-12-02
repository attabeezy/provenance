"""E4: The arithmetic of accusation - base rates, scale, error concentration.

Closed-form computations:
  1. Expected daily false accusations under vendor-claimed FPR at scale.
  2. Bayesian posteriors under average vs. concentrated (subpopulation) FPR.
  3. Likelihood ratios per Gutenberg author from E3 folk-classifier FPRs.
Output: analysis/e4_math.json, figures/e4_lr_by_author.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .. import paths


def posterior(p, tpr, fpr):
    return tpr * p / (tpr * p + fpr * (1 - p))


def main():
    E3 = json.load(open(paths.E3_DETECTOR, encoding="utf-8"))
    tpr = 0.95          # operating point used in E3
    vendor_fpr = 1e-4   # Pangram-claimed population-average FPR

    # 1. scale math: docs scanned per day, share human
    scale = {}
    for n_docs in [1_000_000, 5_000_000]:
        for human_share in [0.5, 0.2, 0.1]:
            human_docs = n_docs * human_share
            scale[f"{n_docs/1e6:.0f}M_docs_{int(human_share*100)}pct_human"] = {
                "human_docs_per_day": human_docs,
                "false_accusations_per_day": human_docs * vendor_fpr,
                "false_accusations_per_year": human_docs * vendor_fpr * 250,
            }
    # per-writer career risk
    for n_submissions in [100, 500]:
        scale[f"writer_{n_submissions}_submissions"] = {
            "p_at_least_one_flag": 1 - (1 - vendor_fpr) ** n_submissions,
        }

    # 2. posteriors: average writer vs. concentrated-outcome writer
    posterior_table = {}
    for prior in [0.5, 0.2, 0.05]:
        posterior_table[f"prior_{prior}"] = {
            "avg_writer_fpr_1e-4": posterior(prior, tpr, vendor_fpr),
            "outlier_writer_fpr_0.30": posterior(prior, tpr, 0.30),
            "outlier_writer_fpr_0.57": posterior(prior, tpr, 0.57),
        }

    # 2b. posterior as a curve over personal FPR: the point is that the
    # inference is a function of the *accused writer's* rate, whatever
    # detector produced the flag. Detector-agnostic by construction.
    fpr_grid = [float(f) for f in np.geomspace(1e-4, 0.7, 30)]
    posterior_curve = {
        f"prior_{prior}": [
            {"fpr": round(f, 6),
             "posterior": round(posterior(prior, tpr, f), 4)}
            for f in fpr_grid
        ]
        for prior in [0.5, 0.2, 0.05]
    }

    # likelihood ratios
    lrs = {}
    for tag in ["W", "H"]:
        by_author = E3[tag]["folk"]["gutenberg_by_author"]
        lrs[tag] = {
            a: {"fpr": v["fpr@95"], "lr": tpr / v["fpr@95"] if v["fpr@95"] > 0 else float("inf")}
            for a, v in by_author.items()
        }

    result = {
        "tpr": tpr, "vendor_fpr": vendor_fpr,
        "scale": scale, "posteriors": posterior_table,
        "posterior_curve": posterior_curve,
        "likelihood_ratios": lrs,
    }
    with open(paths.E4_MATH, "w") as f:
        json.dump(result, f, indent=1)

    print("== expected false accusations (vendor FPR 1e-4) ==")
    for k, v in scale.items():
        if "p_at_least" in v:
            print(f"  {k}: {v['p_at_least_one_flag']:.3f}")
        elif "human_docs_per_day" in v:
            print(f"  {k}: {v['false_accusations_per_day']:.0f}/day, "
                  f"{v['false_accusations_per_year']:.0f}/yr")
    print("== posteriors P(AI | flagged) ==")
    for prior, row in posterior_table.items():
        print(f"  {prior}: avg {row['avg_writer_fpr_1e-4']:.4f} | "
              f"outlier30% {row['outlier_writer_fpr_0.30']:.3f} | "
              f"outlier57% {row['outlier_writer_fpr_0.57']:.3f}")
    print("== LR range across Gutenberg authors ==")
    for tag in ["W", "H"]:
        vals = [v["lr"] for v in lrs[tag].values() if v["lr"] != float("inf")]
        lo, hi = min(vals), max(vals)
        inf_authors = [a for a, v in lrs[tag].items() if v["lr"] == float("inf")]
        print(f"  {tag}: min LR {lo:.1f}, max LR {hi:.0f}, "
              f"inf-FPR authors: {inf_authors}")

    # figure: LR by author with evidentiary thresholds
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 300, "savefig.bbox": "tight",
        "axes.grid": True, "axes.grid.axis": "x", "grid.alpha": 0.2, "grid.linewidth": 0.5,
    })
    authors = list(lrs["W"].keys())
    order = sorted(authors, key=lambda a: lrs["W"][a]["lr"])
    ys = np.arange(len(order))
    w_lr = [min(lrs["W"][a]["lr"], 500) for a in order]
    h_lr = [min(lrs["H"][a]["lr"], 500) for a in order]
    # horizontal bars: readable in a single column
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.barh(ys - 0.2, w_lr, 0.38, color="#0072B2", label="W-classifier")
    ax.barh(ys + 0.2, h_lr, 0.38, color="#D55E00", label="H-classifier")
    ax.set_yticks(ys)
    ax.set_yticklabels([a.split()[-1] for a in order], fontsize=8)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("likelihood ratio of a flag\n(TPR 0.95 / author FPR)", fontsize=9)
    ax.set_xlim(0.8, 600)
    # reference lines for ENFSI bands, keyed in the legend rather than on the bars
    for val, color, style, label in [
        (1, "#000000", ":", "LR 1 (no evidence)"),
        (10, "#555555", "--", "Limited band ends (10)"),
        (100, "#888888", "--", "Moderate band begins (100)"),
    ]:
        ax.axvline(val, color=color, ls=style, lw=1.6)
        ax.plot([], [], color=color, ls=style, lw=1.6, label=label)
    # opaque background keeps the 100 reference line from crossing the legend
    ax.legend(frameon=True, facecolor="white", framealpha=1.0,
              edgecolor="none", fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(paths.figure_path("e4_lr_by_author.png"))
    fig.savefig(paths.figure_path("e4_lr_by_author.pdf"))
    print("saved", paths.figure_path("e4_lr_by_author.png"))

    # figure: posterior curve - the same flag is conclusive for one writer
    # and uninformative for another, as a function of personal FPR only
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    colors = {"prior_0.5": "#333333", "prior_0.2": "#0072B2",
              "prior_0.05": "#D55E00"}
    labels = {"prior_0.5": "prior 50% AI", "prior_0.2": "prior 20% AI",
              "prior_0.05": "prior 5% AI"}
    for k, pts in posterior_curve.items():
        ax.plot([p["fpr"] for p in pts], [p["posterior"] for p in pts],
                color=colors[k], label=labels[k], lw=2)
    ax.axhline(0.5, color="#333333", ls=":", lw=1.6)
    ax.plot([], [], color="#333333", ls=":", lw=1.6,
            label="More likely than not (0.5)")
    ax.set_xscale("log")
    ax.set_xlabel("personal false-positive rate of the flagged writer",
                  fontsize=8)
    ax.set_ylabel("P(AI-written | flag)\nat 95% detector sensitivity",
                  fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(paths.figure_path("e4_posterior_curve.png"))
    fig.savefig(paths.figure_path("e4_posterior_curve.pdf"))
    print("saved", paths.figure_path("e4_posterior_curve.png"))


if __name__ == "__main__":
    main()
