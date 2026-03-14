import csv

from loaders.graph_loader import load_multiview_graph_dataset

# basic fusions
from fusion.graph_fusion import (
    fuse_average,
    fuse_edge_frequency,
    fuse_diffusion,
    fuse_weighted,
    fuse_laplacian,
    fuse_random_walk,
    fuse_low_rank
)

# optimization fusion
from fusion.optimization_fusion import optimize_graph_fusion

from clustering.spectral import spectral_clustering
from evaluation.evaluate import evaluate_clustering


def evaluate_method(name, S, labels, num_clusters):

    pred = spectral_clustering(S, num_clusters)

    acc, nmi, ari, purity = evaluate_clustering(labels, pred, is_hard=True)

    return {
        "method": name,
        "ACC": acc,
        "NMI": nmi,
        "ARI": ari,
        "Purity": purity
    }


def run_dataset(dataset_path, num_clusters):

    graph_list, Xlist, labels, _, num_views, N = load_multiview_graph_dataset(
        dataset_path,
        normalize_type="sym"
    )

    results = []

    # Average Fusion
    S = fuse_average(graph_list)
    results.append(evaluate_method("Average", S, labels, num_clusters))

    # Edge Frequency
    S = fuse_edge_frequency(graph_list)
    results.append(evaluate_method("EdgeFrequency", S, labels, num_clusters))

    # Diffusion
    S = fuse_diffusion(graph_list)
    results.append(evaluate_method("Diffusion", S, labels, num_clusters))

    # Weighted
    S = fuse_weighted(graph_list)
    results.append(evaluate_method("Weighted", S, labels, num_clusters))

    # Laplacian
    S = fuse_laplacian(graph_list)
    results.append(evaluate_method("Laplacian", S, labels, num_clusters))

    # Random Walk
    S = fuse_random_walk(graph_list)
    results.append(evaluate_method("RandomWalk", S, labels, num_clusters))

    # Low Rank
    S = fuse_low_rank(graph_list)
    results.append(evaluate_method("LowRank", S, labels, num_clusters))

    # Optimization (Proposed Method)
    S, weights = optimize_graph_fusion(graph_list)
    results.append(evaluate_method("OptimizationFusion", S, labels, num_clusters))

    return results


if __name__ == "__main__":

    datasets = [
        {"path": "./data/Handwritten.mat", "num_clusters": 10},
        {"path": "./data/MSRCV1_X.mat", "num_clusters": 7},
        {"path": "./data/100Leaves.mat", "num_clusters": 100},
        {"path": "./data/ORL.mat", "num_clusters": 40},
        {"path": "./data/MSRC-v5.mat", "num_clusters": 7},
        {"path": "./data/Wikipedia.mat", "num_clusters": 10},
        {"path": "./data/NUS-WIDE.mat", "num_clusters": 12},
        {"path": "./data/OutdoorScene.mat", "num_clusters": 8},
        {"path": "./data/Prokaryotic.mat", "num_clusters": 4},
        {"path": "./data/ProteinFold.mat", "num_clusters": 27},
    ]

    csv_rows = []

    for dataset in datasets:

        print("\nRunning:", dataset["path"])

        results = run_dataset(dataset["path"], dataset["num_clusters"])

        for r in results:

            csv_rows.append({
                "Dataset": dataset["path"],
                "Method": r["method"],
                "ACC": r["ACC"],
                "NMI": r["NMI"],
                "ARI": r["ARI"],
                "Purity": r["Purity"]
            })

    # Write CSV
    with open("results_comparison.csv", "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=["Dataset", "Method", "ACC", "NMI", "ARI", "Purity"]
        )

        writer.writeheader()

        for row in csv_rows:
            writer.writerow(row)

    print("\n✅ Results saved to results_comparison.csv")
