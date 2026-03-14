import numpy as np

from loaders.graph_loader import load_multiview_graph_dataset
from fusion.optimization_fusion import optimize_graph_fusion

from clustering.spectral import spectral_clustering
from evaluation.evaluate import evaluate_clustering


def run_experiment(dataset_path, num_clusters):

    graph_list, Xlist, labels, _, num_views, N = load_multiview_graph_dataset(
        dataset_path,
        normalize_type="sym"
    )

    print("\nDataset:", dataset_path)
    print(f"Samples: {N}, Views: {num_views}, Clusters: {num_clusters}")
    print("-" * 60)

    # ======================================
    # Optimization-based Fusion
    # ======================================

    S, weights = optimize_graph_fusion(graph_list)

    print("Learned View Weights:", weights)

    pred = spectral_clustering(S, num_clusters)

    acc, nmi, ari, purity = evaluate_clustering(labels, pred, is_hard=True)

    print(
        f"Optimization Fusion -> "
        f"ACC={acc:.4f}, "
        f"NMI={nmi:.4f}, "
        f"ARI={ari:.4f}, "
        f"Purity={purity:.4f}"
    )

    print("-" * 60)

    return acc, nmi, ari, purity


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

    results = {}

    for dataset in datasets:

        acc, nmi, ari, purity = run_experiment(
            dataset["path"],
            dataset["num_clusters"]
        )

        results[dataset["path"]] = (acc, nmi, ari, purity)

    print("\n============== FINAL RESULTS ==============")

    for name, res in results.items():

        print(
            name,
            f"ACC={res[0]:.4f}, NMI={res[1]:.4f}, ARI={res[2]:.4f}, Purity={res[3]:.4f}"
        )
