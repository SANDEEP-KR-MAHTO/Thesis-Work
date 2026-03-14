import numpy as np

from loaders.graph_loader import load_multiview_graph_dataset
from fusion.graph_fusion import (
    fuse_average,
    fuse_edge_frequency,
    fuse_diffusion,
    fuse_weighted,
    fuse_laplacian,
    fuse_random_walk,
    fuse_low_rank
)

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

    results = {}

    # =====================================================
    # 1️⃣ Average Fusion
    # =====================================================
    S_avg = fuse_average(graph_list)

    pred = spectral_clustering(S_avg, num_clusters)

    acc, nmi, ari, purity = evaluate_clustering(labels, pred, is_hard=True)

    results["Average Fusion"] = (acc, nmi, ari, purity)

    print(f"Average Fusion -> ACC={acc:.4f}, NMI={nmi:.4f}, ARI={ari:.4f}, Purity={purity:.4f}")


    # =====================================================
    # 2️⃣ Edge Frequency Fusion
    # =====================================================
    S_freq = fuse_edge_frequency(graph_list)

    pred = spectral_clustering(S_freq, num_clusters)

    acc, nmi, ari, purity = evaluate_clustering(labels, pred, is_hard=True)

    results["Edge Frequency Fusion"] = (acc, nmi, ari, purity)

    print(f"Edge Frequency Fusion -> ACC={acc:.4f}, NMI={nmi:.4f}, ARI={ari:.4f}, Purity={purity:.4f}")


    # =====================================================
    # 3️⃣ Diffusion Fusion
    # =====================================================
    S_diff = fuse_diffusion(graph_list, steps=2)

    pred = spectral_clustering(S_diff, num_clusters)

    acc, nmi, ari, purity = evaluate_clustering(labels, pred, is_hard=True)

    results["Diffusion Fusion"] = (acc, nmi, ari, purity)

    print(f"Diffusion Fusion -> ACC={acc:.4f}, NMI={nmi:.4f}, ARI={ari:.4f}, Purity={purity:.4f}")


    # =====================================================
    # 4️⃣ Weighted Fusion
    # =====================================================
    S_weight = fuse_weighted(graph_list)

    pred = spectral_clustering(S_weight, num_clusters)

    acc, nmi, ari, purity = evaluate_clustering(labels, pred, is_hard=True)

    results["Weighted Fusion"] = (acc, nmi, ari, purity)

    print(f"Weighted Fusion -> ACC={acc:.4f}, NMI={nmi:.4f}, ARI={ari:.4f}, Purity={purity:.4f}")


    # =====================================================
    # 5️⃣ Laplacian Fusion
    # =====================================================
    S_lap = fuse_laplacian(graph_list)

    pred = spectral_clustering(S_lap, num_clusters)

    acc, nmi, ari, purity = evaluate_clustering(labels, pred, is_hard=True)

    results["Laplacian Fusion"] = (acc, nmi, ari, purity)

    print(f"Laplacian Fusion -> ACC={acc:.4f}, NMI={nmi:.4f}, ARI={ari:.4f}, Purity={purity:.4f}")


    # =====================================================
    # 6️⃣ Random Walk Fusion
    # =====================================================
    S_rw = fuse_random_walk(graph_list, steps=2)

    pred = spectral_clustering(S_rw, num_clusters)

    acc, nmi, ari, purity = evaluate_clustering(labels, pred, is_hard=True)

    results["Random Walk Fusion"] = (acc, nmi, ari, purity)

    print(f"Random Walk Fusion -> ACC={acc:.4f}, NMI={nmi:.4f}, ARI={ari:.4f}, Purity={purity:.4f}")


    # =====================================================
    # 7️⃣ Low Rank Fusion
    # =====================================================
    S_lr = fuse_low_rank(graph_list)

    pred = spectral_clustering(S_lr, num_clusters)

    acc, nmi, ari, purity = evaluate_clustering(labels, pred, is_hard=True)

    results["Low Rank Fusion"] = (acc, nmi, ari, purity)

    print(f"Low Rank Fusion -> ACC={acc:.4f}, NMI={nmi:.4f}, ARI={ari:.4f}, Purity={purity:.4f}")

    print("-" * 60)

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

    final_results = {}

    for dataset in datasets:

        results = run_experiment(dataset["path"], dataset["num_clusters"])

        final_results[dataset["path"]] = results

    print("\n================ FINAL RESULTS ================")

    for dataset_name, methods in final_results.items():

        print(f"\nDataset: {dataset_name}")

        for method, scores in methods.items():

            acc, nmi, ari, purity = scores

            print(
                f"{method} -> "
                f"ACC={acc:.4f}, "
                f"NMI={nmi:.4f}, "
                f"ARI={ari:.4f}, "
                f"Purity={purity:.4f}"
            )

        print("-" * 60)
