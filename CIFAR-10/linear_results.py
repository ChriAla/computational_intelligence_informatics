import argparse
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def unpickle(path):
    with open(path, "rb") as file:
        return pickle.load(file, encoding="bytes")


def timed(label, function):
    start = time.perf_counter()
    value = function()
    elapsed = time.perf_counter() - start
    print(f"{label}: {elapsed:.2f} seconds", flush=True)
    return value, elapsed


def load_cifar10(data_dir):
    train_batches = [unpickle(data_dir / f"data_batch_{i}") for i in range(1, 6)]
    test_batch = unpickle(data_dir / "test_batch")
    x_train = np.concatenate([batch[b"data"] for batch in train_batches])
    y_train = np.concatenate([batch[b"labels"] for batch in train_batches])
    x_test = np.asarray(test_batch[b"data"])
    y_test = np.asarray(test_batch[b"labels"])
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
        title="Confusion Matrix - Linear SVM",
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
    values = [train_accuracy, test_accuracy]
    bars = ax.bar(["Training", "Test"], values, color=["#4c78a8", "#f58518"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Linear SVM - Accuracy")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, value in zip(bars, values):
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
    ax.set_title("Linear SVM - Execution Times")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    max_value = max(values, default=1)
    for bar, value in zip(bars, values):
        ax.text(value + max_value * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{value:.2f} min", va="center")
    fig.tight_layout()
    fig.savefig(output_dir / "execution_times.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train a linear SVM on CIFAR-10 and save visualizations.")
    parser.add_argument("--data-dir", type=Path, default=Path("."),
                        help="directory containing data_batch_1..5 and test_batch")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="where to save figures and results.txt")
    args = parser.parse_args()
    output_dir = args.output_dir or args.data_dir / "svm_visualizations" / "Linear_SVM"
    output_dir.mkdir(parents=True, exist_ok=True)

    (x_train, y_train, x_test, y_test), load_time = timed(
        "Loading data", lambda: load_cifar10(args.data_dir))
    print("Training images:", x_train.shape)
    print("Training labels:", y_train.shape)
    print("Testing images:", x_test.shape)
    print("Testing labels:", y_test.shape)

    model = make_pipeline(
        StandardScaler(with_mean=False),
        SVC(kernel="linear", C=1),
    )
    _, training_time = timed("Model training", lambda: model.fit(x_train, y_train))
    train_predictions, train_prediction_time = timed(
        "Training prediction", lambda: model.predict(x_train))
    test_predictions, test_prediction_time = timed(
        "Test prediction", lambda: model.predict(x_test))

    train_accuracy = accuracy_score(y_train, train_predictions)
    test_accuracy = accuracy_score(y_test, test_predictions)
    print(f"Training accuracy: {train_accuracy:.2%}")
    print(f"Test accuracy: {test_accuracy:.2%}")

    matrix = save_confusion_matrix(y_test, test_predictions, output_dir)
    save_prediction_examples(x_test, y_test, test_predictions, output_dir, True,
                             "correct_predictions.png", "Six Correct Predictions")
    save_prediction_examples(x_test, y_test, test_predictions, output_dir, False,
                             "incorrect_predictions.png", "Six Incorrect Predictions")
    save_accuracy_plot(train_accuracy, test_accuracy, output_dir)

    times = {
        "Loading data": load_time,
        "Model training": training_time,
        "Training prediction": train_prediction_time,
        "Test prediction": test_prediction_time,
    }
    save_execution_times(times, output_dir)

    results_path = output_dir / "results.txt"
    with results_path.open("w", encoding="utf-8") as file:
        file.write("CIFAR-10 Linear SVM results\n")
        file.write("=" * 40 + "\n")
        file.write("Model: StandardScaler(with_mean=False) + SVC(kernel='linear', C=1)\n")
        file.write(f"Training images: {len(y_train)}\n")
        file.write(f"Test images: {len(y_test)}\n")
        file.write(f"Training accuracy: {train_accuracy:.4%}\n")
        file.write(f"Test accuracy: {test_accuracy:.4%}\n\n")
        file.write("Execution times (seconds):\n")
        for label, elapsed in times.items():
            file.write(f"  {label}: {elapsed:.2f}\n")
        file.write("\nTest confusion matrix (rows=true, columns=predicted):\n")
        file.write(" " + " ".join(f"{name:>10}" for name in CLASS_NAMES) + "\n")
        for name, row in zip(CLASS_NAMES, matrix):
            file.write(f"{name:>10} " + " ".join(f"{value:10d}" for value in row) + "\n")
    print(f"Saved figures and results to: {output_dir}")


if __name__ == "__main__":
    main()
