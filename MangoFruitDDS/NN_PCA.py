import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline


CLASS_NAMES = [
    "Alternaria",
    "Anthracnose",
    "Black Mould Rot",
    "Healthy",
    "Stem end Rot",
]
IMAGE_SIZE = (32, 32)
K_VALUES = [1, 3, 5]
RANDOM_STATE = 42
TRAIN_ACCURACY_SAMPLE_SIZE = 2000


def timed(label, function):
    start = time.perf_counter()
    value = function()
    elapsed = time.perf_counter() - start
    print(f"{label}: {elapsed / 60:.2f} min ({elapsed:.1f} sec)", flush=True)
    return value, elapsed


def load_images(data_dir):
    images = []
    labels = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Class folder not found: {class_dir}")
        for image_path in sorted(class_dir.glob("*.jpg")):
            with Image.open(image_path) as image:
                image = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
                images.append(np.asarray(image, dtype=np.uint8))
            labels.append(class_index)
    if not images:
        raise FileNotFoundError(f"No JPG images found in class folders under {data_dir}")
    images = np.asarray(images, dtype=np.uint8)
    labels = np.asarray(labels, dtype=np.int64)
    features = images.reshape(len(images), -1).astype(np.float32) / 255.0
    return images, features, labels


def plot_confusion_matrix(y_true, y_pred, output_dir):
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[name.replace("_", " ") for name in CLASS_NAMES],
    )
    fig, ax = plt.subplots(figsize=(12, 10))
    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        xticks_rotation=45,
        colorbar=False,
    )
    ax.set_title("Confusion Matrix - Nearest Neighbor with PCA")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    return matrix


def plot_prediction_examples(images, y_true, y_pred, output_dir, correct=True):
    if correct:
        indices = np.flatnonzero(y_true == y_pred)
        title = "Six Correct Predictions"
        filename = "correct_predictions.png"
        title_color = "#18794e"
    else:
        indices = np.flatnonzero(y_true != y_pred)
        title = "Six Incorrect Predictions"
        filename = "incorrect_predictions.png"
        title_color = "#b42318"

    rng = np.random.default_rng(RANDOM_STATE)
    selected = rng.choice(indices, size=min(6, len(indices)), replace=False)
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    fig.suptitle(title, fontsize=16, color=title_color, fontweight="bold")
    flat_axes = list(axes.flat)
    for ax, index in zip(flat_axes, selected):
        ax.imshow(images[index], interpolation="lanczos")
        ax.set_title(
            f"Actual: {CLASS_NAMES[y_true[index]].replace('_', ' ')}\n"
            f"Predicted: {CLASS_NAMES[y_pred[index]].replace('_', ' ')}",
            fontsize=9,
        )
        ax.axis("off")
    for ax in flat_axes[len(selected):]:
        ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_dir / filename, dpi=300, bbox_inches="tight")


def plot_accuracies(train_accuracy, test_accuracy, output_dir):
    values = [train_accuracy, test_accuracy]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        ["Training (LOO sample)", "Test"],
        values,
        color=["#4c78a8", "#f58518"],
        width=0.58,
    )
    ax.set_title("Nearest Neighbor with PCA - Accuracy")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f"{value:.2%}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(output_dir / "training_test_accuracy.png", dpi=300, bbox_inches="tight")


def plot_times(times, output_dir):
    labels = list(times)
    values_minutes = [times[label] / 60 for label in labels]
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(
        labels,
        values_minutes,
        color=["#72b7b2", "#eeca3b", "#b279a2", "#ff9da6", "#4c78a8", "#f58518", "#54a24b"],
    )
    ax.invert_yaxis()
    ax.set_title("Nearest Neighbor with PCA - Execution Times")
    ax.set_xlabel("Time (minutes)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    largest = max(values_minutes) if values_minutes else 1
    ax.set_xlim(0, max(largest * 1.2, 0.1))
    for bar, value in zip(bars, values_minutes):
        ax.text(
            value + largest * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f} min",
            va="center",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(output_dir / "execution_times.png", dpi=300, bbox_inches="tight")


def leave_one_out_sample_predictions(model, x_train, y_train, sample_indices):
    predictions = np.empty(len(sample_indices), dtype=np.int64)
    for output_index, train_index in enumerate(sample_indices):
        _, neighbors = model.kneighbors(
            x_train[train_index:train_index + 1],
            n_neighbors=model.n_neighbors + 1,
        )
        valid_neighbors = neighbors[0] != train_index
        nearest = neighbors[0][valid_neighbors][:model.n_neighbors]
        predictions[output_index] = np.bincount(
            y_train[nearest], minlength=len(CLASS_NAMES)
        ).argmax()
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(
            r"C:\Users\User\ChrisAla\AI Master\υπολογιστική νοημοσύνη\ergasia 1\MangoFruitDDS\SenMangoFruitDDS_original"
        ),
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    output_dir = args.output_dir or args.data_dir.parent / "visualization" / "6.Nearest_Neighbor_CV_PCA"
    output_dir.mkdir(parents=True, exist_ok=True)

    (images, features, labels), load_time = timed(
        "Loading and scaling data",
        lambda: load_images(args.data_dir),
    )
    print("Images:", images.shape)
    print("Features:", features.shape)
    print("Labels:", labels.shape)
    class_counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    print("Images per class:")
    for class_name, count in zip(CLASS_NAMES, class_counts):
        print(f"  {class_name.replace('_', ' ')}: {count}")

    all_indices = np.arange(len(labels))
    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    x_train, y_train = features[train_indices], labels[train_indices]
    x_test, y_test = features[test_indices], labels[test_indices]
    test_images = images[test_indices]
    print("Training images:", x_train.shape)
    print("Training labels:", y_train.shape)
    print("Testing images:", x_test.shape)
    print("Testing labels:", y_test.shape)

    pipeline = Pipeline([
        ("pca", PCA(n_components=0.90, svd_solver="full", copy=True)),
        ("knn", KNeighborsClassifier(n_jobs=-1)),
    ])
    search = GridSearchCV(
        pipeline,
        param_grid={"knn__n_neighbors": K_VALUES},
        scoring="accuracy",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        refit=False,
        n_jobs=1,
        verbose=2,
        return_train_score=True,
    )
    search, tuning_time = timed(
        "PCA + Nearest Neighbor parameter search with 3-fold CV",
        lambda: search.fit(x_train, y_train),
    )
    best_k = search.best_params_["knn__n_neighbors"]
    best_index = search.best_index_
    cv_accuracy = search.cv_results_["mean_test_score"][best_index]
    print(f"Selected k: {best_k}")
    print(f"Mean cross-validation accuracy: {cv_accuracy:.2%}")
    print("Candidate results:")
    for params, mean_score, std_score, mean_fit, mean_score_time in zip(
        search.cv_results_["params"],
        search.cv_results_["mean_test_score"],
        search.cv_results_["std_test_score"],
        search.cv_results_["mean_fit_time"],
        search.cv_results_["mean_score_time"],
    ):
        print(
            f"  {params}: accuracy={mean_score:.2%} (+/- {std_score:.2%}), "
            f"fit={mean_fit:.1f}s, score={mean_score_time:.1f}s"
        )

    pca = PCA(n_components=0.90, svd_solver="full", copy=True)
    x_train_pca, pca_fit_time = timed(
        "Final PCA fit + training transform",
        lambda: pca.fit_transform(x_train),
    )
    x_test_pca, test_transform_time = timed(
        "Final PCA test transform",
        lambda: pca.transform(x_test),
    )
    print(
        f"Final PCA components: {pca.n_components_}; "
        f"variance retained: {pca.explained_variance_ratio_.sum():.4%}"
    )

    model = KNeighborsClassifier(n_neighbors=best_k, n_jobs=-1)
    model, final_fit_time = timed(
        "Final Nearest Neighbor fit on all training images",
        lambda: model.fit(x_train_pca, y_train),
    )
    rng = np.random.default_rng(RANDOM_STATE)
    sample_indices = np.sort(
        rng.choice(
            len(y_train),
            size=min(TRAIN_ACCURACY_SAMPLE_SIZE, len(y_train)),
            replace=False,
        )
    )
    train_sample_predictions, train_prediction_time = timed(
        "Training leave-one-out sample prediction",
        lambda: leave_one_out_sample_predictions(model, x_train_pca, y_train, sample_indices),
    )
    test_predictions, test_prediction_time = timed(
        "Final test prediction",
        lambda: model.predict(x_test_pca),
    )

    train_accuracy = accuracy_score(y_train[sample_indices], train_sample_predictions)
    test_accuracy = accuracy_score(y_test, test_predictions)
    print(
        f"Training leave-one-out sample accuracy ({len(sample_indices)} images): "
        f"{train_accuracy:.2%}"
    )
    print(f"Final test accuracy: {test_accuracy:.2%}")

    matrix = plot_confusion_matrix(y_test, test_predictions, output_dir)
    plot_prediction_examples(test_images, y_test, test_predictions, output_dir, correct=True)
    plot_prediction_examples(test_images, y_test, test_predictions, output_dir, correct=False)
    plot_accuracies(train_accuracy, test_accuracy, output_dir)
    times = {
        "Loading and scaling": load_time,
        "PCA + Nearest Neighbor 3-fold search": tuning_time,
        "Final PCA fit": pca_fit_time,
        "Test PCA transform": test_transform_time,
        "Final Nearest Neighbor fit": final_fit_time,
        "Training LOO sample prediction": train_prediction_time,
        "Test prediction": test_prediction_time,
    }
    plot_times(times, output_dir)

    results = [
        "Nearest Neighbor (k-NN) with PCA and 3-fold cross-validation",
        f"Total images: {len(labels)}",
        f"Class count: {len(CLASS_NAMES)}",
        f"Image size: {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]} RGB",
        "Pixel scaling: divide by 255",
        f"Train/test split: {1 - args.test_size:.0%}/{args.test_size:.0%}",
        "Cross-validation: StratifiedKFold, 3 folds, shuffle=True, random_state=42",
        "PCA in each fold: retain 90% variance; fitted on that fold's training portion",
        f"k values tested: {K_VALUES}",
        f"Selected k: {best_k}",
        f"Mean 3-fold CV accuracy: {cv_accuracy:.4%}",
        f"Final PCA components: {pca.n_components_}",
        f"Final PCA variance retained: {pca.explained_variance_ratio_.sum():.4%}",
        f"Training LOO sample size: {len(sample_indices)}",
        f"Training LOO sample accuracy: {train_accuracy:.4%}",
        f"Test accuracy: {test_accuracy:.4%}",
        f"Training images: {len(train_indices)}",
        f"Test images: {len(test_indices)}",
        "",
        "Images per class:",
    ]
    for class_name, count in zip(CLASS_NAMES, class_counts):
        results.append(f"  {class_name.replace('_', ' ')}: {count}")
    results.extend([
        "",
        "Execution times (seconds):",
    ])
    for label, elapsed in times.items():
        results.append(f"  {label}: {elapsed:.2f}")
    results.extend([
        "",
        "Cross-validation candidate results:",
    ])
    for params, mean_score, std_score, mean_fit, mean_score_time in zip(
        search.cv_results_["params"],
        search.cv_results_["mean_test_score"],
        search.cv_results_["std_test_score"],
        search.cv_results_["mean_fit_time"],
        search.cv_results_["mean_score_time"],
    ):
        results.append(
            f"{params}: mean accuracy={mean_score:.4%}, std={std_score:.4%}, "
            f"mean fit={mean_fit:.2f} sec, mean score={mean_score_time:.2f} sec"
        )
    results.extend([
        "",
        "Test confusion matrix (rows=true, columns=predicted):",
        " " + " ".join(f"{name.replace('_', ' '):>20}" for name in CLASS_NAMES),
    ])
    for class_name, row in zip(CLASS_NAMES, matrix):
        results.append(
            f"{class_name.replace('_', ' '):>20} "
            + " ".join(f"{value:20d}" for value in row)
        )
    (output_dir / "results.txt").write_text("\n".join(results), encoding="utf-8")
    print(f"Visualizations and results saved in: {output_dir.resolve()}")
    print(
        f"Total CV search + final PCA + final Nearest Neighbor fit: "
        f"{(tuning_time + pca_fit_time + final_fit_time) / 60:.2f} min"
    )
    plt.show()


if __name__ == "__main__":
    main()
