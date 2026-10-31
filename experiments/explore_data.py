"""Explore only the 60,000 Fashion-MNIST training images and saved splits.

Run from the repository root with:
    .venv/Scripts/python.exe -m experiments.explore_data

Writes five figures, computed JSON statistics, and an English Markdown report
to logs/stage1_data/. No data are downloaded and no splits are created.
"""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torchvision
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from experiments.splits import get_indices


OUTPUT_DIR = Path("logs/stage1_data")


def pixel_moments(images):
    """Keep per-image sufficient statistics without allocating a scaled dataset."""
    flat = images.reshape(len(images), -1)
    sums = flat.sum(axis=1, dtype=np.float64)
    squared_sums = np.einsum("ij,ij->i", flat, flat, dtype=np.float64)
    nonzero_counts = np.count_nonzero(flat, axis=1)
    return sums, squared_sums, nonzero_counts


def normalisation_stats(sums, squared_sums, pixels_per_image, indices=None):
    """Population mean/std on the same [0, 1] scale as ToTensor."""
    if indices is not None:
        sums, squared_sums = sums[indices], squared_sums[indices]
    n_pixels = len(sums) * pixels_per_image
    mean = sums.sum() / (n_pixels * 255.0)
    variance = squared_sums.sum() / (n_pixels * 255.0**2) - mean**2
    return {"mean": float(mean), "std": float(np.sqrt(max(0.0, variance)))}


def class_statistics(images, labels, names, sums, nonzero_counts):
    means, stds, per_class = [], [], {}
    pixels_per_image = int(np.prod(images.shape[1:]))
    for label, name in enumerate(names):
        mask = labels == label
        pixels = images[mask].astype(np.float64) / 255.0
        means.append(pixels.mean(axis=0))
        stds.append(pixels.std(axis=0))
        n_pixels = int(mask.sum()) * pixels_per_image
        per_class[name] = {
            "mean_intensity": float(sums[mask].sum() / (n_pixels * 255.0)),
            "fraction_nonzero_pixels": float(nonzero_counts[mask].sum() / n_pixels),
        }
    return np.stack(means), np.stack(stds), per_class


def find_duplicates(images, labels):
    """Group identical raw image bytes by MD5, retaining their label sets."""
    groups = {}
    for image, label in zip(images, labels):
        digest = hashlib.md5(image.tobytes()).digest()
        if digest not in groups:
            groups[digest] = [0, set()]
        groups[digest][0] += 1
        groups[digest][1].add(int(label))
    duplicates = [group for group in groups.values() if group[0] > 1]
    return {
        "n_duplicate_groups": len(duplicates),
        "n_conflicting_label_groups": sum(len(group[1]) > 1 for group in duplicates),
        "n_images_in_duplicate_groups": sum(group[0] for group in duplicates),
        "n_redundant_images": sum(group[0] - 1 for group in duplicates),
    }


def most_correlated_pairs(correlations, names):
    pairs = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]
    pairs.sort(key=lambda pair: (-correlations[pair], pair))
    return [[names[i], names[j], float(correlations[i, j])] for i, j in pairs[:5]]


def evaluate_proxies(images, labels, names, train_indices, val_indices):
    """Fit both proxies using only the fixed hold-out training partition."""
    train_pixels = images[train_indices].reshape(len(train_indices), -1).astype(np.float32)
    val_pixels = images[val_indices].reshape(len(val_indices), -1).astype(np.float32)
    train_pixels /= 255.0
    val_pixels /= 255.0
    train_labels, val_labels = labels[train_indices], labels[val_indices]

    means = np.stack([
        train_pixels[train_labels == label].mean(axis=0, dtype=np.float64)
        for label in range(len(names))
    ]).astype(np.float32)
    # The common squared norm of each validation image cancels in argmin.
    distances = (means * means).sum(axis=1) - 2.0 * (val_pixels @ means.T)
    mean_predictions = distances.argmin(axis=1)

    pca = PCA(n_components=50, svd_solver="randomized", iterated_power=3, random_state=0)
    # Use the same transform for training and validation, including the
    # approximate randomized solver's projection onto the fitted components.
    pca.fit(train_pixels)
    train_components = pca.transform(train_pixels)
    val_components = pca.transform(val_pixels)
    classifier = KNeighborsClassifier(n_neighbors=5, algorithm="brute", n_jobs=-1)
    classifier.fit(train_components, train_labels)
    predictions = classifier.predict(val_components)

    counts = confusion_matrix(val_labels, predictions, labels=np.arange(len(names)))
    recalls = counts.diagonal() / counts.sum(axis=1)
    pairs = [(i, j) for i in range(len(names)) for j in range(len(names)) if i != j]
    pairs.sort(key=lambda pair: (-int(counts[pair]), pair))
    stats = {
        "n_holdout_train": len(train_indices),
        "n_holdout_validation": len(val_indices),
        "nearest_class_mean_accuracy": float(accuracy_score(val_labels, mean_predictions)),
        "pca50_knn5_accuracy": float(accuracy_score(val_labels, predictions)),
        "pca50_knn5_per_class_recall": dict(zip(names, recalls.tolist())),
        "top_confused_pairs": [[names[i], names[j], int(counts[i, j])] for i, j in pairs[:5]],
        "pca_components": int(pca.n_components_),
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        "pca_random_state": 0,
        "pca_iterated_power": 3,
        "knn_neighbors": 5,
        "confusion_counts": counts.tolist(),
    }
    return stats, counts


def save_figure(plt, fig, filename):
    fig.savefig(OUTPUT_DIR / filename, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_samples(plt, images, labels, names):
    rng = np.random.RandomState(0)
    fig, axes = plt.subplots(len(names), 10, figsize=(12, 12))
    for label, name in enumerate(names):
        selected = rng.choice(np.flatnonzero(labels == label), size=10, replace=False)
        for column, index in enumerate(selected):
            ax = axes[label, column]
            ax.imshow(images[index], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[label, 0].set_ylabel(name, rotation=0, ha="right", va="center", labelpad=12)
    fig.suptitle("Fashion-MNIST training samples (RandomState seed 0)")
    fig.tight_layout(rect=(0, 0, 1, 0.97), pad=0.4)
    save_figure(plt, fig, "samples_grid.png")


def plot_class_images(plt, means, stds, names):
    fig, axes = plt.subplots(2, len(names), figsize=(17, 4))
    for column, name in enumerate(names):
        axes[0, column].set_title(name, fontsize=9)
        for row, values in enumerate((means, stds)):
            axes[row, column].imshow(values[column], cmap="gray", vmin=0, vmax=1)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
    axes[0, 0].set_ylabel("Mean")
    axes[1, 0].set_ylabel("Pixel std")
    fig.suptitle("Per-class images: common grayscale range [0, 1]")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save_figure(plt, fig, "class_mean_images.png")


def plot_matrix(plt, values, names, title, filename, percentages=False):
    fig, ax = plt.subplots(figsize=(11, 9))
    artist = ax.imshow(values, cmap="Blues" if percentages else "coolwarm",
                        vmin=0 if percentages else -1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_title(title)
    ax.set_xlabel("Predicted class" if percentages else "Class")
    ax.set_ylabel("True class" if percentages else "Class")
    for i in range(len(names)):
        for j in range(len(names)):
            value = values[i, j]
            label = f"{value:.1%}" if percentages else f"{value:.2f}"
            dark = value > 0.55 if percentages else abs(value) > 0.6
            ax.text(j, i, label, ha="center", va="center", fontsize=8,
                    color="white" if dark else "black")
    colorbar = fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Row fraction" if percentages else "Pearson correlation")
    fig.tight_layout()
    save_figure(plt, fig, filename)


def plot_histogram(plt, images, mean, std):
    # Weighted unique values give exactly the histogram of all pixels while
    # avoiding a 47-million-element floating-point copy.
    counts = np.bincount(images.reshape(-1), minlength=256)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(np.arange(256) / 255.0, weights=counts, bins=64, range=(0, 1),
            color="slateblue", edgecolor="white", linewidth=0.3)
    ax.set_yscale("log")
    ax.axvline(mean, color="darkorange", linewidth=2, label=f"Mean = {mean:.4f}")
    ax.axvline(mean + std, color="crimson", linestyle="--",
               label=f"Mean + std (std = {std:.4f})")
    if mean - std >= 0:
        ax.axvline(mean - std, color="crimson", linestyle="--")
    ax.set(xlim=(0, 1), xlabel="Pixel intensity [0, 1]", ylabel="Pixel count (log scale)",
           title="All Fashion-MNIST training pixels (64 bins)")
    ax.legend()
    fig.tight_layout()
    save_figure(plt, fig, "pixel_histogram.png")


def create_figures(images, labels, stats, means, stds, correlations, confusion):
    names = stats["class_names"]
    plot_samples(plt, images, labels, names)
    plot_class_images(plt, means, stds, names)
    plot_matrix(plt, correlations, names, "Class-mean image Pearson correlations",
                "class_similarity.png")
    plot_histogram(plt, images, stats["pixel_mean"], stats["pixel_std"])
    row_fractions = confusion / confusion.sum(axis=1, keepdims=True)
    accuracy = stats["proxy_classifiers"]["pca50_knn5_accuracy"]
    plot_matrix(plt, row_fractions, names,
                f"Hold-out PCA-50 + 5-NN (accuracy: {accuracy:.2%})",
                "proxy_confusion.png", percentages=True)


def write_report(stats):
    proxy = stats["proxy_classifiers"]
    duplicates = stats["exact_duplicates"]
    differences = stats["norm_stats_per_split"]["max_abs_diff_vs_full"]
    class_counts = "; ".join(
        f"{name}: {count:,}" for name, count in zip(stats["class_names"], stats["class_counts"])
    )
    lines = [
        "# Fashion-MNIST training data exploration", "",
        f"Only the {stats['n_images']:,} training images were loaded; no official test data were used.",
        f"Images: {' × '.join(map(str, stats['image_shape']))} pixels; raw dtype: {stats['dtype']}.",
        f"Class counts: {class_counts}.",
        f"Largest minus smallest class count: {max(stats['class_counts']) - min(stats['class_counts']):,}.",
        "", "## Pixel statistics and normalisation", "",
        f"Full training mean/std on [0, 1]: **{stats['pixel_mean']:.4f} / {stats['pixel_std']:.4f}** (population std).",
        f"Zero pixels: {stats['fraction_zero_pixels']:.2%} of all training pixels.",
        "Training-part statistics from the existing fixed splits:",
    ]
    for name, values in stats["norm_stats_per_split"].items():
        if name == "max_abs_diff_vs_full":
            continue
        lines.append(
            f"- {name}: mean {values['mean']:.4f}, std {values['std']:.4f}; "
            f"absolute differences {values['abs_diff_vs_full']['mean']:.8f} / "
            f"{values['abs_diff_vs_full']['std']:.8f}."
        )
    lines.extend([
        f"Maximum absolute mean/std differences vs full: {differences['mean']:.8f} / {differences['std']:.8f}.",
        f"These equal {differences['mean'] / stats['pixel_std']:.6f} normalised units of mean shift and "
        f"{differences['std'] / stats['pixel_std']:.4%} of the full std, so using the full-training-set "
        "constants in Normalize for every split leaks no meaningful validation information.",
        "", "## Exact duplicates", "",
        f"MD5 duplicate groups: {duplicates['n_duplicate_groups']:,}; "
        f"images in those groups: {duplicates['n_images_in_duplicate_groups']:,}; "
        f"groups with conflicting labels: {duplicates['n_conflicting_label_groups']:,}.",
        "", "## Hold-out proxy classifiers", "",
        f"Both proxies fit {proxy['n_holdout_train']:,} images and validate on {proxy['n_holdout_validation']:,} images from the saved split.",
        f"Nearest class mean on raw pixels: **{proxy['nearest_class_mean_accuracy']:.2%}** accuracy.",
        f"PCA-50 + 5-NN: **{proxy['pca50_knn5_accuracy']:.2%}** accuracy; PCA is fitted on hold-out training images only.",
        "Per-class PCA + 5-NN recall: " + "; ".join(
            f"{name}: {recall:.2%}" for name, recall in proxy["pca50_knn5_per_class_recall"].items()
        ) + ".",
        "Largest directional confusion counts: " + "; ".join(
            f"{true} → {predicted}: {count:,}" for true, predicted, count in proxy["top_confused_pairs"]
        ) + ".",
        "Most correlated distinct class means: " + "; ".join(
            f"{first} / {second}: {correlation:.4f}"
            for first, second, correlation in stats["class_mean_correlation_top_pairs"]
        ) + ".",
        "The proxies measure pixel-space similarity; these validation scores are not final-model test results.",
        "", "## Figures", "",
        "- [Ten random training examples per class](samples_grid.png)",
        "- [Per-class mean and pixel-standard-deviation images](class_mean_images.png)",
        "- [Class-mean Pearson correlation heatmap](class_similarity.png)",
        "- [All-pixel histogram on a log count scale](pixel_histogram.png)",
        "- [Row-normalised hold-out PCA + 5-NN confusion](proxy_confusion.png)",
    ])
    (OUTPUT_DIR / "data_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    started = perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = torchvision.datasets.FashionMNIST(root="./data", train=True, download=False)
    images = dataset.data.numpy()
    labels = dataset.targets.numpy()
    names = list(dataset.classes)
    if images.shape != (60_000, 28, 28) or labels.shape != (60_000,):
        raise ValueError("Expected the complete 60,000-image Fashion-MNIST training set.")
    train_indices, val_indices = get_indices("holdout", labels=labels)
    sums, squared_sums, nonzero_counts = pixel_moments(images)
    pixels_per_image = int(np.prod(images.shape[1:]))
    full = normalisation_stats(sums, squared_sums, pixels_per_image)
    split_stats = {}
    for name, indices in [("holdout", train_indices)] + [
        (f"cv_fold{fold}", get_indices("cv", fold=fold, labels=labels)[0])
        for fold in range(5)
    ]:
        values = normalisation_stats(sums, squared_sums, pixels_per_image, indices)
        values["n_train"] = len(indices)
        values["abs_diff_vs_full"] = {
            key: abs(values[key] - full[key]) for key in ("mean", "std")
        }
        split_stats[name] = values
    split_stats["max_abs_diff_vs_full"] = {
        key: max(value["abs_diff_vs_full"][key] for value in split_stats.values())
        for key in ("mean", "std")
    }
    means, stds, per_class = class_statistics(images, labels, names, sums, nonzero_counts)
    correlations = np.corrcoef(means.reshape(len(names), -1))
    # Bound BLAS/OpenMP threads to avoid oversubscription on many-core laptops.
    # The requested KNeighborsClassifier itself still uses n_jobs=-1.
    with threadpool_limits(limits=min(8, os.cpu_count() or 1)):
        proxy_stats, confusion = evaluate_proxies(images, labels, names, train_indices, val_indices)
    stats = {
        "n_images": len(images),
        "image_shape": list(images.shape[1:]),
        "dtype": str(images.dtype),
        "class_names": names,
        "class_counts": np.bincount(labels, minlength=len(names)).tolist(),
        "pixel_mean": full["mean"],
        "pixel_std": full["std"],
        "fraction_zero_pixels": float(1.0 - nonzero_counts.sum() / images.size),
        "norm_stats_per_split": split_stats,
        "per_class": per_class,
        "exact_duplicates": find_duplicates(images, labels),
        "proxy_classifiers": proxy_stats,
        "class_mean_correlation_top_pairs": most_correlated_pairs(correlations, names),
    }
    create_figures(images, labels, stats, means, stds, correlations, confusion)
    (OUTPUT_DIR / "data_stats.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_report(stats)
    print(f"Explored {len(images):,} training images; {len(names)} classes.")
    print(f"Pixel mean/std [0, 1]: {full['mean']:.4f} / {full['std']:.4f}; "
          f"zero pixels: {stats['fraction_zero_pixels']:.2%}.")
    differences = split_stats["max_abs_diff_vs_full"]
    print(f"Max split-vs-full mean/std differences: {differences['mean']:.8f} / {differences['std']:.8f}.")
    duplicates = stats["exact_duplicates"]
    print(f"Exact duplicate groups: {duplicates['n_duplicate_groups']}; "
          f"conflicting labels: {duplicates['n_conflicting_label_groups']}.")
    print(f"Hold-out accuracy: nearest class mean {proxy_stats['nearest_class_mean_accuracy']:.2%}; "
          f"PCA-50 + 5-NN {proxy_stats['pca50_knn5_accuracy']:.2%}.")
    print(f"Saved 7 outputs to {OUTPUT_DIR.as_posix()}/ in {perf_counter() - started:.1f}s.")


if __name__ == "__main__":
    main()
