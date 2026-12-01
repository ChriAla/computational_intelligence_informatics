import argparse
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import SVC


CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def unpickle(path):
    with open(path, "rb") as file:
        return pickle.load(file, encoding="bytes")


def timed(label, function):
    start = time.perf_counter()
    value = function()
    elapsed = time.perf_counter() - start
    print(f"{label}: {elapsed / 60:.2f} min ({elapsed:.1f} sec)", flush=True)
    return value, elapsed


def load_cifar10(data_dir):
    batches = [unpickle(data_dir / f"data_batch_{i}") for i in range(1, 6)]
    test_batch = unpickle(data_dir / "test_batch")

    x_train = np.concatenate([batch[b"data"] for batch in batches]).astype(np.float32)
    y_train = np.concatenate([batch[b"labels"] for batch in batches]).astype(np.int64)

    x_test = np.asarray(test_batch[b"data"], dtype=np.float32)
    y_test = np.asarray(test_batch[b"labels"], dtype=np.int64)

    x_train /= 255.0
    x_test /= 255.0

    return x_train, y_train, x_test, y_test


def plot_confusion_matrix(y_true, y_pred, output_dir):
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(10))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        xticks_rotation=45,
        colorbar=False,
    )
    ax.set_title("Confusion Matrix - RBF SVM with PCA")
    fig.tight_layout()
    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )


def plot_prediction_examples(x_test, y_test, y_pred, output_dir, correct=True):
    if correct:
        indices = np.flatnonzero(y_test == y_pred)
        title = "Six Correct Predictions"
        filename = "correct_predictions.png"
        title_color = "#18794e"
    else:
        indices = np.flatnonzero(y_test != y_pred)
        title = "Six Incorrect Predictions"
        filename = "incorrect_predictions.png"
        title_color = "#b42318"

    rng = np.random.default_rng(42)
    selected = rng.choice(indices, size=6, replace=False)

    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    fig.suptitle(title, fontsize=16, color=title_color, fontweight="bold")

    for ax, index in zip(axes.flat, selected):
        image = x_test[index].reshape(3, 32, 32).transpose(1, 2, 0)
        ax.imshow(np.clip(image, 0, 1), interpolation="lanczos")
        ax.set_title(
            f"Actual: {CLASS_NAMES[y_test[index]]}\n"
            f"Predicted: {CLASS_NAMES[y_pred[index]]}",
            fontsize=10,
        )
        ax.axis("off")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )


def plot_accuracies(train_accuracy, test_accuracy, output_dir):
    values = [train_accuracy, test_accuracy]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        ["Training", "Test"],
        values,
        color=["#4c78a8", "#f58518"],
        width=0.58,
    )

    ax.set_title("RBF SVM with PCA - Accuracy")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: f"{value:.0%}")
    )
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
    fig.savefig(
        output_dir / "training_test_accuracy.png",
        dpi=300,
        bbox_inches="tight",
    )


def plot_times(times, output_dir):
    labels = [
        "Loading and scaling",
        "Parameter search",
        "Tuning PCA",
        "Validation PCA transform",
        "Final PCA",
        "Test PCA transform",
        "Final SVM training",
        "Training prediction",
        "Test prediction",
    ]
    values_minutes = [value / 60 for value in times]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(
        labels,
        values_minutes,
        color=[
            "#72b7b2",
            "#eeca3b",
            "#b279a2",
            "#ff9da6",
            "#9d755d",
            "#bab0ac",
            "#4c78a8",
            "#f58518",
            "#54a24b",
        ],
    )

    ax.invert_yaxis()
    ax.set_title("RBF SVM with PCA - Execution Times")
    ax.set_xlabel("Time (minutes)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    largest = max(values_minutes) if values_minutes else 1
    ax.set_xlim(0, largest * 1.2)

    for bar, value in zip(bars, values_minutes):
        ax.text(
            value + largest * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f} min",
            va="center",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(
        output_dir / "execution_times.png",
        dpi=300,
        bbox_inches="tight",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--tune-size", type=int, default=10000)
    args = parser.parse_args()

    output_dir = Path("svm_visualizations") / "rbf_PCA_validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    (x_train, y_train, x_test, y_test), load_time = timed(
        "Loading and scaling data",
        lambda: load_cifar10(args.data_dir),
    )

    print("Training images:", x_train.shape)
    print("Training labels:", y_train.shape)
    print("Testing images:", x_test.shape)
    print("Testing labels:", y_test.shape)

    tune_split = StratifiedShuffleSplit(
        n_splits=1,
        train_size=args.tune_size,
        random_state=42,
    )
    tune_indices, _ = next(tune_split.split(x_train, y_train))

    x_tune = x_train[tune_indices]
    y_tune = y_train[tune_indices]

    validation_split = StratifiedShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=43,
    )
    subtrain_indices, validation_indices = next(
        validation_split.split(x_tune, y_tune)
    )

    x_subtrain = x_tune[subtrain_indices]
    y_subtrain = y_tune[subtrain_indices]
    x_validation = x_tune[validation_indices]
    y_validation = y_tune[validation_indices]

    print("Parameter-selection training images:", x_subtrain.shape)
    print("Validation images:", x_validation.shape)

    tuning_pca = PCA(n_components=0.90, svd_solver="full")
    x_subtrain_pca, tuning_pca_time = timed(
        "Tuning PCA fit + training transform",
        lambda: tuning_pca.fit_transform(x_subtrain),
    )
    x_validation_pca, validation_pca_time = timed(
        "Validation PCA transform",
        lambda: tuning_pca.transform(x_validation),
    )

    print(
        f"Tuning PCA components: {tuning_pca.n_components_}; "
        f"variance retained: "
        f"{tuning_pca.explained_variance_ratio_.sum():.4%}"
    )

    c_values = [10, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    gamma_values = [0.002, 0.003, 0.004, 0.005, 0.006]

    candidates = [
        {"C": c_value, "gamma": gamma_value}
        for c_value in c_values
        for gamma_value in gamma_values
    ]

    candidate_results = []
    best_params = None
    best_validation_accuracy = -1.0
    search_start = time.perf_counter()

    for params in candidates:
        model = SVC(kernel="rbf", **params)

        model, fit_time = timed(
            f"RBF SVM fit with {params}",
            lambda: model.fit(x_subtrain_pca, y_subtrain),
        )

        validation_predictions, prediction_time = timed(
            f"Validation prediction with {params}",
            lambda: model.predict(x_validation_pca),
        )

        validation_accuracy = accuracy_score(
            y_validation,
            validation_predictions,
        )

        candidate_results.append(
            (params, validation_accuracy, fit_time, prediction_time)
        )

        print(
            f"{params}: validation accuracy={validation_accuracy:.2%}"
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_params = params

    search_time = time.perf_counter() - search_start

    print("Selected parameters:", best_params)
    print(f"Best validation accuracy: {best_validation_accuracy:.2%}")
    print(
        f"Parameter search time: "
        f"{search_time / 60:.2f} min ({search_time:.1f} sec)"
    )

    final_pca = PCA(n_components=0.90, svd_solver="full", copy=True)

    x_train_pca, final_pca_time = timed(
        "Final PCA fit + training transform on all 50,000 images",
        lambda: final_pca.fit_transform(x_train),
    )

    print(
        f"Final PCA components: {final_pca.n_components_}; "
        f"variance retained: "
        f"{final_pca.explained_variance_ratio_.sum():.4%}"
    )

    x_test_pca, test_pca_time = timed(
        "Final PCA test transform",
        lambda: final_pca.transform(x_test),
    )

    final_model = SVC(kernel="rbf", **best_params)

    final_model, final_fit_time = timed(
        "Final RBF SVM fit on all 50,000 training images",
        lambda: final_model.fit(x_train_pca, y_train),
    )

    train_predictions, train_prediction_time = timed(
        "Final training prediction",
        lambda: final_model.predict(x_train_pca),
    )

    test_predictions, test_prediction_time = timed(
        "Final test prediction",
        lambda: final_model.predict(x_test_pca),
    )

    train_accuracy = accuracy_score(y_train, train_predictions)
    test_accuracy = accuracy_score(y_test, test_predictions)

    print(f"Final training accuracy: {train_accuracy:.2%}")
    print(f"Final test accuracy: {test_accuracy:.2%}")

    plot_confusion_matrix(y_test, test_predictions, output_dir)
    plot_prediction_examples(
        x_test,
        y_test,
        test_predictions,
        output_dir,
        correct=True,
    )
    plot_prediction_examples(
        x_test,
        y_test,
        test_predictions,
        output_dir,
        correct=False,
    )
    plot_accuracies(train_accuracy, test_accuracy, output_dir)
    plot_times(
        [
            load_time,
            search_time,
            tuning_pca_time,
            validation_pca_time,
            final_pca_time,
            test_pca_time,
            final_fit_time,
            train_prediction_time,
            test_prediction_time,
        ],
        output_dir,
    )

    results = [
        "RBF SVM with PCA and validation-based parameter selection",
        f"Selected C: {best_params['C']}",
        f"Selected gamma: {best_params['gamma']}",
        f"Best validation accuracy: {best_validation_accuracy:.2%}",
        f"Final training accuracy: {train_accuracy:.2%}",
        f"Final test accuracy: {test_accuracy:.2%}",
        f"Tuning PCA components: {tuning_pca.n_components_}",
        f"Tuning PCA variance retained: {tuning_pca.explained_variance_ratio_.sum():.4%}",
        f"Final PCA components: {final_pca.n_components_}",
        f"Final PCA variance retained: {final_pca.explained_variance_ratio_.sum():.4%}",
        f"Loading time: {load_time:.2f} sec",
        f"Parameter search time: {search_time:.2f} sec",
        f"Tuning PCA time: {tuning_pca_time:.2f} sec",
        f"Validation PCA transform time: {validation_pca_time:.2f} sec",
        f"Final PCA time: {final_pca_time:.2f} sec",
        f"Test PCA transform time: {test_pca_time:.2f} sec",
        f"Final SVM training time: {final_fit_time:.2f} sec",
        f"Training prediction time: {train_prediction_time:.2f} sec",
        f"Test prediction time: {test_prediction_time:.2f} sec",
        "",
        "Validation results for each parameter combination:",
    ]

    for params, score, fit_time, prediction_time in candidate_results:
        results.append(
            f"{params}: validation accuracy={score:.2%}, "
            f"fit time={fit_time:.2f} sec, "
            f"prediction time={prediction_time:.2f} sec"
        )

    (output_dir / "results.txt").write_text(
        "\n".join(results),
        encoding="utf-8",
    )

    print(f"Visualizations and results saved in: {output_dir.resolve()}")

    plt.show()


if __name__ == "__main__":
    main()