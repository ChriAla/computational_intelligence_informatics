import argparse
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline


CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
K_VALUES = [1, 3, 5]
RANDOM_STATE = 42
TRAIN_ACCURACY_SAMPLE_SIZE = 2000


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


def original_image(flat_image):
    return flat_image.reshape(3, 32, 32).transpose(1, 2, 0)


def save_confusion_matrix(y_true, y_pred, output_dir):
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)))
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(CLASS_NAMES)), yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        xlabel="Predicted label", ylabel="True label",
        title="Confusion Matrix - Nearest Neighbor with PCA",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, f"{matrix[row, col]}", ha="center", va="center",
                    color="white" if matrix[row, col] > threshold else "#12345a", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return matrix


def save_prediction_examples(images, y_true, y_pred, output_dir, correct, filename, title):
    candidates = np.flatnonzero(y_true == y_pred) if correct else np.flatnonzero(y_true != y_pred)
    chosen = candidates[:6]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(title, color="#167a4a" if correct else "#b42318",
                 fontsize=24, fontweight="bold")
    flat_axes = list(axes.flat)
    for ax, index in zip(flat_axes, chosen):
        ax.imshow(original_image(images[index]), interpolation="lanczos")
        ax.set_title(f"Actual: {CLASS_NAMES[y_true[index]]}\n"
                     f"Predicted: {CLASS_NAMES[y_pred[index]]}", fontsize=13)
        ax.axis("off")
    for ax in flat_axes[len(chosen):]:
        ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def save_accuracy_plot(train_accuracy, test_accuracy, output_dir):
    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.bar(["Training (LOO sample)", "Test"],
                  [train_accuracy, test_accuracy], color=["#4c78a8", "#f58518"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Nearest Neighbor with PCA - Accuracy")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, value in zip(bars, [train_accuracy, test_accuracy]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.025,
                f"{value:.2%}", ha="center", va="bottom", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "training_test_accuracy.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def save_execution_times(times, output_dir):
    labels = list(times)
    values = [times[label] / 60 for label in labels]
    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(labels, values, color=plt.cm.tab10(np.arange(len(labels))))
    ax.set_xlabel("Time (minutes)")
    ax.set_title("Nearest Neighbor with PCA - Execution Times")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, value in zip(bars, values):
        ax.text(value + max(values, default=1) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{value:.2f} min", va="center")
    fig.tight_layout()
    fig.savefig(output_dir / "execution_times.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def leave_one_out_sample_predictions(model, x_train, y_train, sample_indices):
    """Predict sampled training rows while excluding each row itself as a neighbor."""
    predictions = np.empty(len(sample_indices), dtype=np.int64)
    for output_index, train_index in enumerate(sample_indices):
        distances, neighbors = model.kneighbors(x_train[train_index:train_index + 1],
                                                 n_neighbors=model.n_neighbors + 1)
        valid = neighbors[0] != train_index
        nearest = neighbors[0][valid][:model.n_neighbors]
        predictions[output_index] = np.bincount(
            y_train[nearest], minlength=len(CLASS_NAMES)
        ).argmax()
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--tune-size", type=int, default=10000,
                        help="stratified subset used for hyperparameter selection")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    output_dir = args.output_dir or args.data_dir / "svm_visualizations" / "Nearest_Neighbor_CV_PCA"
    output_dir.mkdir(parents=True, exist_ok=True)

    (x_train, y_train, x_test, y_test), load_time = timed(
        "Loading and scaling data", lambda: load_cifar10(args.data_dir))
    print("Train:", x_train.shape, " Test:", x_test.shape)

    tune_split = StratifiedShuffleSplit(n_splits=1, train_size=args.tune_size,
                                        random_state=RANDOM_STATE)
    tune_indices, _ = next(tune_split.split(x_train, y_train))
    x_tune, y_tune = x_train[tune_indices], y_train[tune_indices]

    pipeline = Pipeline([
        ("pca", PCA(n_components=0.90, svd_solver="full", copy=True)),
        ("knn", KNeighborsClassifier(n_jobs=-1)),
    ])
    search = GridSearchCV(
        pipeline,
        param_grid={"knn__n_neighbors": K_VALUES},
        scoring="accuracy",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        refit=False, n_jobs=1, verbose=2, return_train_score=True,
    )
    search, tuning_time = timed("3-fold CV parameter search",
                                lambda: search.fit(x_tune, y_tune))
    best_k = search.best_params_["knn__n_neighbors"]
    best_index = search.best_index_
    cv_accuracy = search.cv_results_["mean_test_score"][best_index]
    print(f"Selected k: {best_k}")
    print(f"Mean cross-validation accuracy: {cv_accuracy:.2%}")
    print("Candidate results:")
    for params, mean_score, std_score, mean_fit, mean_score_time in zip(
            search.cv_results_["params"], search.cv_results_["mean_test_score"],
            search.cv_results_["std_test_score"], search.cv_results_["mean_fit_time"],
            search.cv_results_["mean_score_time"]):
        print(f"  {params}: accuracy={mean_score:.2%} (+/- {std_score:.2%}), "
              f"fit={mean_fit:.1f}s, score={mean_score_time:.1f}s")

    pca = PCA(n_components=0.90, svd_solver="full", copy=True)
    x_train_pca, final_pca_time = timed("Final PCA fit + train transform",
                                        lambda: pca.fit_transform(x_train))
    x_test_pca, test_transform_time = timed("Test PCA transform",
                                             lambda: pca.transform(x_test))
    print(f"Final PCA components: {pca.n_components_}; "
          f"variance retained: {pca.explained_variance_ratio_.sum():.4%}")

    model = KNeighborsClassifier(n_neighbors=best_k, n_jobs=-1)
    model, final_fit_time = timed("Final Nearest Neighbor fit on all training images",
                                  lambda: model.fit(x_train_pca, y_train))

    rng = np.random.default_rng(RANDOM_STATE)
    sample_indices = np.sort(rng.choice(
        len(y_train), size=min(TRAIN_ACCURACY_SAMPLE_SIZE, len(y_train)), replace=False))
    (train_sample_predictions, train_prediction_time) = timed(
        "Training leave-one-out sample prediction",
        lambda: leave_one_out_sample_predictions(model, x_train_pca, y_train, sample_indices))
    test_predictions, test_prediction_time = timed(
        "Final test prediction", lambda: model.predict(x_test_pca))

    train_accuracy = accuracy_score(y_train[sample_indices], train_sample_predictions)
    test_accuracy = accuracy_score(y_test, test_predictions)
    print(f"Training leave-one-out sample accuracy ({len(sample_indices)} images): "
          f"{train_accuracy:.2%}")
    print(f"Final test accuracy: {test_accuracy:.2%}")

    save_confusion_matrix(y_test, test_predictions, output_dir)
    save_prediction_examples(x_test, y_test, test_predictions, output_dir, True,
                             "correct_predictions.png", "Six Correct Predictions")
    save_prediction_examples(x_test, y_test, test_predictions, output_dir, False,
                             "incorrect_predictions.png", "Six Incorrect Predictions")
    save_accuracy_plot(train_accuracy, test_accuracy, output_dir)

    times = {
        "Loading and scaling": load_time,
        "3-fold CV parameter search": tuning_time,
        "Final PCA": final_pca_time,
        "Test PCA transform": test_transform_time,
        "Final Nearest Neighbor fit": final_fit_time,
        "Training LOO sample prediction": train_prediction_time,
        "Test prediction": test_prediction_time,
    }
    save_execution_times(times, output_dir)

    matrix = confusion_matrix(y_test, test_predictions, labels=np.arange(len(CLASS_NAMES)))
    results_path = output_dir / "results.txt"
    with results_path.open("w", encoding="utf-8") as file:
        file.write("Nearest Neighbor (k-NN) with PCA and 3-fold cross-validation\n")
        file.write("=" * 64 + "\n")
        file.write(f"k values tested: {K_VALUES}\n")
        file.write(f"Selected k: {best_k}\n")
        file.write(f"Mean 3-fold CV accuracy: {cv_accuracy:.4%}\n")
        file.write(f"Tuning subset size: {len(y_tune)}\n")
        file.write(f"Final PCA components: {pca.n_components_}\n")
        file.write(f"Final PCA variance retained: {pca.explained_variance_ratio_.sum():.4%}\n")
        file.write(f"Training LOO sample accuracy ({len(sample_indices)} images): {train_accuracy:.4%}\n")
        file.write(f"Test accuracy: {test_accuracy:.4%}\n\n")
        file.write("Execution times (seconds):\n")
        for label, elapsed in times.items():
            file.write(f"  {label}: {elapsed:.2f}\n")
        file.write("\nCross-validation candidate results:\n")
        for params, mean_score, std_score in zip(
                search.cv_results_["params"], search.cv_results_["mean_test_score"],
                search.cv_results_["std_test_score"]):
            file.write(f"  {params}: mean={mean_score:.4%}, std={std_score:.4%}\n")
        file.write("\nTest confusion matrix (rows=true, columns=predicted):\n")
        file.write(" " + " ".join(f"{name:>10}" for name in CLASS_NAMES) + "\n")
        for name, row in zip(CLASS_NAMES, matrix):
            file.write(f"{name:>10} " + " ".join(f"{value:10d}" for value in row) + "\n")
    print(f"Saved visualizations and results to: {output_dir}")


if __name__ == "__main__":
    main()
