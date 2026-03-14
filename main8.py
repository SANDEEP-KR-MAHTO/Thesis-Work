import numpy as np

from loaders.graph_loader import load_multiview_graph_dataset

from fusion.hybrid_fusion8 import hybrid_diffusion_rw_weighted_lowrank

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

    # ===============================================
    # Hybrid Fusion #8
    # Diffusion + Random Walk + Weighted + Low Rank
    # ===============================================

    S = hybrid_diffusion_rw_weighted_lowrank(graph_list)

    pred = spectral_clustering(S, num_clusters)

    acc, nmi, ari, purity = evaluate_clustering(labels, pred, is_hard=True)

    results["Diffusion + Random Walk + Weighted + Low Rank"] = (acc, nmi, ari, purity)

    print(
        f"Diffusion + Random Walk + Weighted + Low Rank -> "
        f"ACC={acc:.4f}, "
        f"NMI={nmi:.4f}, "
        f"ARI={ari:.4f}, "
        f"Purity={purity:.4f}"
    )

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
