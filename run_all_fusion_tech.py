import csv

from loaders.graph_loader import load_multiview_graph_dataset

# Basic fusion
from fusion.graph_fusion import (
    fuse_average,
    fuse_edge_frequency,
    fuse_diffusion,
    fuse_weighted,
    fuse_laplacian,
    fuse_random_walk,
    fuse_low_rank
)

# Hybrid fusions
from fusion.hybrid_fusion1 import hybrid_diffusion_weighted
from fusion.hybrid_fusion2 import hybrid_randomwalk_weighted
from fusion.hybrid_fusion3 import hybrid_diffusion_randomwalk
from fusion.hybrid_fusion4 import hybrid_diffusion_rw_weighted
from fusion.hybrid_fusion5 import hybrid_diffusion_rw_lowrank
from fusion.hybrid_fusion6 import hybrid_diffusion_weighted_lowrank
from fusion.hybrid_fusion7 import hybrid_randomwalk_weighted_lowrank
from fusion.hybrid_fusion8 import hybrid_diffusion_rw_weighted_lowrank

# Optimization
from fusion.optimization_fusion import optimize_graph_fusion

from clustering.spectral import spectral_clustering
from evaluation.evaluate import evaluate_clustering


def evaluate(S, labels, k):

    pred = spectral_clustering(S, k)

    acc, nmi, ari, purity = evaluate_clustering(labels, pred, is_hard=True)

    return acc, nmi, purity


def run_all_methods(graph_list, labels, k):

    results = {}

    # ----- Basic Methods -----

    S = fuse_average(graph_list)
    results["Average"] = evaluate(S, labels, k)

    S = fuse_edge_frequency(graph_list)
    results["EdgeFreq"] = evaluate(S, labels, k)

    S = fuse_diffusion(graph_list)
    results["Diffusion"] = evaluate(S, labels, k)

    S = fuse_weighted(graph_list)
    results["Weighted"] = evaluate(S, labels, k)

    S = fuse_laplacian(graph_list)
    results["Laplacian"] = evaluate(S, labels, k)

    S = fuse_random_walk(graph_list)
    results["RandomWalk"] = evaluate(S, labels, k)

    S = fuse_low_rank(graph_list)
    results["LowRank"] = evaluate(S, labels, k)

    # ----- Hybrid Methods -----

    S = hybrid_diffusion_weighted(graph_list)
    results["Diff+Weight"] = evaluate(S, labels, k)

    S = hybrid_randomwalk_weighted(graph_list)
    results["RW+Weight"] = evaluate(S, labels, k)

    S = hybrid_diffusion_randomwalk(graph_list)
    results["Diff+RW"] = evaluate(S, labels, k)

    S = hybrid_diffusion_rw_weighted(graph_list)
    results["Diff+RW+Weight"] = evaluate(S, labels, k)

    S = hybrid_diffusion_rw_lowrank(graph_list)
    results["Diff+RW+LowRank"] = evaluate(S, labels, k)

    S = hybrid_diffusion_weighted_lowrank(graph_list)
    results["Diff+Weight+LowRank"] = evaluate(S, labels, k)

    S = hybrid_randomwalk_weighted_lowrank(graph_list)
    results["RW+Weight+LowRank"] = evaluate(S, labels, k)

    S = hybrid_diffusion_rw_weighted_lowrank(graph_list)
    results["Diff+RW+Weight+LowRank"] = evaluate(S, labels, k)

    # ----- Optimization (Proposed) -----

    S, weights = optimize_graph_fusion(graph_list)
    results["Optimization"] = evaluate(S, labels, k)

    return results


if __name__ == "__main__":

    datasets = [
        {"name": "100Leaves", "path": "./data/100Leaves.mat", "num_clusters": 100},
        {"name": "Handwritten", "path": "./data/Handwritten.mat", "num_clusters": 10},
        {"name": "MSRC-v5", "path": "./data/MSRC-v5.mat", "num_clusters": 7},
        {"name": "MSRCV1_X", "path": "./data/MSRCV1_X.mat", "num_clusters": 7},
        {"name": "ORL", "path": "./data/ORL.mat", "num_clusters": 40},
        {"name": "Wikipedia", "path": "./data/Wikipedia.mat", "num_clusters": 10},
        {"name": "Prokaryotic", "path": "./data/Prokaryotic.mat", "num_clusters": 4},
        {"name": "ProteinFold", "path": "./data/ProteinFold.mat", "num_clusters": 27},
        {"name": "OutdoorScene", "path": "./data/OutdoorScene.mat", "num_clusters": 8},
    ]

    table = []

    for d in datasets:

        print("Running:", d["name"])

        graph_list, Xlist, labels, _, num_views, N = load_multiview_graph_dataset(
            d["path"],
            normalize_type="sym"
        )

        results = run_all_methods(graph_list, labels, d["num_clusters"])

        row = {"Dataset": d["name"]}

        for method in results:

            acc, nmi, purity = results[method]

            row[f"{method}_ACC"] = acc
            row[f"{method}_NMI"] = nmi
            row[f"{method}_Purity"] = purity

        table.append(row)

    # ----- Save CSV -----

    fields = list(table[0].keys())

    with open("comparison.csv", "w", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=fields)

        writer.writeheader()

        for row in table:
            writer.writerow(row)

    print("\n✅ CSV saved as comparison.csv")
