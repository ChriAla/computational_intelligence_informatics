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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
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
    ax.set_title("Confusion Matrix - RBF SVM One-vs-Rest")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=300, bbox_inches="tight")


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
    fig.savefig(output_dir / filename, dpi=300, bbox_inches="tight")


def plot_accuracies(train_accuracy, test_accuracy, output_dir):
    values = [train_accuracy, test_accuracy]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        ["Training", "Test"],
        values,
        color=["#4c78a8", "#f58518"],
        width=0.58,
    )

    ax.set_title("RBF SVM One-vs-Rest Accuracy")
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
        "PCA + OVR parameter search",
        "Final PCA fit",
        "Test PCA transform",
        "Final OVR SVM training",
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
            "#4c78a8",
            "#f58518",
            "#54a24b",
        ],
    )

    ax.invert_yaxis()
    ax.set_title("RBF SVM One-vs-Rest Execution Times")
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

    output_dir = Path("svm_visualizations") / "OVR_CV_PCA"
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

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=43,
    )

    pipeline = Pipeline([
        ("pca", PCA(n_components=0.90, svd_solver="full")),
        (
            "ovr",
            OneVsRestClassifier(
                SVC(kernel="rbf"),
            ),
        ),
    ])

    search = GridSearchCV(
        pipeline,
        param_grid={
            "ovr__estimator__C": [10, 100, 300, 500, 700, 1000],
            "ovr__estimator__gamma": [0.002, 0.004, 0.006],
        },
        scoring="accuracy",
        cv=cv,
        refit=False,
        n_jobs=1,
        verbose=2,
        return_train_score=True,
    )

    search, tuning_time = timed(
        "PCA + OVR SVM parameter search with 3-fold CV",
        lambda: search.fit(x_tune, y_tune),
    )

    best = search.best_params_
    best_row = search.best_index_
    best_cv_accuracy = search.cv_results_["mean_test_score"][best_row]

    print("Selected parameters:", best)
    print(f"Mean cross-validation accuracy: {best_cv_accuracy:.2%}")
    print("Candidate results:")

    for params, fit_time, score in zip(
        search.cv_results_["params"],
        search.cv_results_["mean_fit_time"],
        search.cv_results_["mean_test_score"],
    ):
        print(
            f"  {params}: mean fit time={fit_time:.1f} sec, "
            f"mean CV accuracy={score:.2%}"
        )

    pca = PCA(n_components=0.90, svd_solver="full", copy=True)

    x_train_pca, pca_fit_time = timed(
        "Final PCA fit + train transform",
        lambda: pca.fit_transform(x_train),
    )

    print(
        f"Final PCA components: {pca.n_components_}; "
        f"variance retained: {pca.explained_variance_ratio_.sum():.4%}"
    )

    x_test_pca, test_transform_time = timed(
        "Final PCA test transform",
        lambda: pca.transform(x_test),
    )

    final_model = OneVsRestClassifier(
        SVC(
            kernel="rbf",
            C=best["ovr__estimator__C"],
            gamma=best["ovr__estimator__gamma"],
        )
    )

    final_model, final_fit_time = timed(
        "Final OVR SVM fit on all 50,000 training images",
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
            tuning_time,
            pca_fit_time,
            test_transform_time,
            final_fit_time,
            train_prediction_time,
            test_prediction_time,
        ],
        output_dir,
    )

    results = [
        "RBF SVM One-vs-Rest with PCA and 3-fold cross-validation",
        f"Selected C: {best['ovr__estimator__C']}",
        f"Selected gamma: {best['ovr__estimator__gamma']}",
        f"Mean cross-validation accuracy: {best_cv_accuracy:.2%}",
        f"Final training accuracy: {train_accuracy:.2%}",
        f"Final test accuracy: {test_accuracy:.2%}",
        f"Final PCA components: {pca.n_components_}",
        f"Final PCA variance retained: {pca.explained_variance_ratio_.sum():.4%}",
        f"Loading time: {load_time:.2f} sec",
        f"PCA + OVR parameter search time: {tuning_time:.2f} sec",
        f"Final PCA fit time: {pca_fit_time:.2f} sec",
        f"Test PCA transform time: {test_transform_time:.2f} sec",
        f"Final OVR SVM training time: {final_fit_time:.2f} sec",
        f"Training prediction time: {train_prediction_time:.2f} sec",
        f"Test prediction time: {test_prediction_time:.2f} sec",
        "",
        "Cross-validation results for each parameter combination:",
    ]

    for params, score, fit_time in zip(
        search.cv_results_["params"],
        search.cv_results_["mean_test_score"],
        search.cv_results_["mean_fit_time"],
    ):
        results.append(
            f"{params}: mean CV accuracy={score:.2%}, "
            f"mean fit time={fit_time:.2f} sec"
        )

    (output_dir / "results.txt").write_text(
        "\n".join(results),
        encoding="utf-8",
    )

    print(f"Visualizations and results saved in: {output_dir.resolve()}")
    print(
        f"Total CV search + final PCA + final SVM fit: "
        f"{(tuning_time + pca_fit_time + final_fit_time) / 60:.2f} min"
    )

    plt.show()


if __name__ == "__main__":
    main()