import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


CLASS_NAMES = [
    "Alternaria",
    "Anthracnose",
    "Black Mould Rot",
    "Healthy",
    "Stem end Rot",
]
IMAGE_SIZE = (32, 32)
RANDOM_STATE = 42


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

        image_paths = sorted(
            path for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
        )

        for image_path in image_paths:
            with Image.open(image_path) as image:
                image = image.convert("RGB").resize(
                    IMAGE_SIZE,
                    Image.Resampling.LANCZOS,
                )
                images.append(np.asarray(image, dtype=np.uint8))
            labels.append(class_index)

    if not images:
        raise FileNotFoundError(
            f"No JPG images found in class folders under {data_dir}"
        )

    images = np.asarray(images, dtype=np.uint8)
    labels = np.asarray(labels, dtype=np.int64)
    features = images.reshape(len(images), -1).astype(np.float32) / 255.0

    return images, features, labels


def save_confusion_matrix(y_true, y_pred, output_dir):
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(CLASS_NAMES)),
    )
    display_names = CLASS_NAMES

    fig, ax = plt.subplots(figsize=(13, 11))
    image = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(display_names)),
        yticks=np.arange(len(display_names)),
        xticklabels=display_names,
        yticklabels=display_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix - Linear SVM",
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                f"{matrix[row, col]}",
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "#12345a",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()
    plt.close(fig)

    return matrix


def save_prediction_examples(
    images,
    y_true,
    y_pred,
    output_dir,
    correct,
    filename,
    title,
):
    if correct:
        candidates = np.flatnonzero(y_true == y_pred)
        title_color = "#167a4a"
    else:
        candidates = np.flatnonzero(y_true != y_pred)
        title_color = "#b42318"

    chosen = candidates[:6]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(title, color=title_color, fontsize=24, fontweight="bold")

    flat_axes = list(axes.flat)
    for ax, index in zip(flat_axes, chosen):
        ax.imshow(images[index], interpolation="lanczos")
        ax.set_title(
            f"Actual: {CLASS_NAMES[y_true[index]]}\n"
            f"Predicted: {CLASS_NAMES[y_pred[index]]}",
            fontsize=12,
        )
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
    bars = ax.bar(
        ["Training", "Test"],
        values,
        color=["#4c78a8", "#f58518"],
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Linear SVM - Accuracy")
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
    plt.show()
    plt.close(fig)


def save_execution_times(times, output_dir):
    labels = list(times)
    values = [times[label] / 60 for label in labels]

    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(
        labels,
        values,
        color=plt.cm.tab10(np.arange(len(labels))),
    )

    ax.set_xlabel("Time (minutes)")
    ax.set_title("Linear SVM - Execution Times")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    largest = max(values, default=1)
    for bar, value in zip(bars, values):
        ax.text(
            value + largest * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f} min",
            va="center",
        )

    fig.tight_layout()
    fig.savefig(
        output_dir / "execution_times.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(
            r"C:\Users\User\ChrisAla\AI Master\υπολογιστική νοημοσύνη"
            r"\ergasia 1\MangoFruitDDS\SenMangoFruitDDS_original"
        ),
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    output_dir = args.output_dir or (
        args.data_dir.parent / "visualization" / "1.Linear_SVM"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    (images, features, labels), loading_time = timed(
        "Loading, resizing and scaling images",
        lambda: load_images(args.data_dir),
    )

    print("Images:", images.shape)
    print("Features:", features.shape)
    print("Labels:", labels.shape)
    print("Images per class:")

    class_counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    for class_name, count in zip(CLASS_NAMES, class_counts):
        print(f"  {class_name}: {count}")

    indices = np.arange(len(labels))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    x_train, y_train = features[train_indices], labels[train_indices]
    x_test, y_test = features[test_indices], labels[test_indices]
    test_images = images[test_indices]

    model = SVC(
        kernel="linear",
        C=1.0,
        decision_function_shape="ovo",
    )
    model, fit_time = timed(
        "Final Linear SVM fit",
        lambda: model.fit(x_train, y_train),
    )

    train_predictions, train_prediction_time = timed(
        "Training prediction",
        lambda: model.predict(x_train),
    )
    test_predictions, test_prediction_time = timed(
        "Test prediction",
        lambda: model.predict(x_test),
    )

    train_accuracy = accuracy_score(y_train, train_predictions)
    test_accuracy = accuracy_score(y_test, test_predictions)

    print(f"Training accuracy: {train_accuracy:.2%}")
    print(f"Test accuracy: {test_accuracy:.2%}")

    matrix = save_confusion_matrix(y_test, test_predictions, output_dir)

    save_prediction_examples(
        test_images,
        y_test,
        test_predictions,
        output_dir,
        True,
        "correct_predictions.png",
        "Six Correct Predictions",
    )
    save_prediction_examples(
        test_images,
        y_test,
        test_predictions,
        output_dir,
        False,
        "incorrect_predictions.png",
        "Six Incorrect Predictions",
    )
    save_accuracy_plot(train_accuracy, test_accuracy, output_dir)

    times = {
        "Loading, resizing and scaling": loading_time,
        "Final Linear SVM fit": fit_time,
        "Training prediction": train_prediction_time,
        "Test prediction": test_prediction_time,
    }
    save_execution_times(times, output_dir)

    results_path = output_dir / "results.txt"
    with results_path.open("w", encoding="utf-8") as file:
        file.write("Step 1: Linear SVM without PCA\n")
        file.write("=" * 34 + "\n")
        file.write(f"Total images: {len(labels)}\n")
        file.write(f"Class count: {len(CLASS_NAMES)}\n")
        file.write(f"Image resize: {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]} RGB\n")
        file.write("Pixel scaling: divide by 255\n")
        file.write(
            f"Train/test split: "
            f"{1 - args.test_size:.0%}/{args.test_size:.0%}\n"
        )
        file.write(f"Split random state: {RANDOM_STATE}\n")
        file.write("SVM kernel: linear\n")
        file.write("C: 1.0\n")
        file.write("Multiclass strategy: one-vs-one\n")
        file.write(f"Training images: {len(train_indices)}\n")
        file.write(f"Test images: {len(test_indices)}\n")
        file.write(f"Training accuracy: {train_accuracy:.4%}\n")
        file.write(f"Test accuracy: {test_accuracy:.4%}\n\n")

        file.write("Images per class:\n")
        for class_name, count in zip(CLASS_NAMES, class_counts):
            file.write(f"  {class_name}: {count}\n")

        file.write("\nExecution times (seconds):\n")
        for label, elapsed in times.items():
            file.write(f"  {label}: {elapsed:.2f}\n")

        file.write(
            "\nTest confusion matrix "
            "(rows=true, columns=predicted):\n"
        )
        file.write(" " + " ".join(
            f"{name:>20}" for name in CLASS_NAMES
        ) + "\n")

        for name, row in zip(CLASS_NAMES, matrix):
            file.write(
                f"{name:>20} "
                + " ".join(f"{value:20d}" for value in row)
                + "\n"
            )

    print(f"Visualizations and results saved in: {output_dir}")


if __name__ == "__main__":
    main()