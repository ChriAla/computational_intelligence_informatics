import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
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
C_VALUES = [10, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
GAMMA_VALUES = [0.002, 0.003, 0.004, 0.005, 0.006]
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
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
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
            f"No images found in class folders under {data_dir}"
        )

    images = np.asarray(images, dtype=np.uint8)
    labels = np.asarray(labels, dtype=np.int64)
    features = images.reshape(len(images), -1).astype(np.float32) / 255.0

    return images, features, labels


def plot_confusion_matrix(y_true, y_pred, output_dir):
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(CLASS_NAMES)),
    )
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )

    fig, ax = plt.subplots(figsize=(12, 10))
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
    plt.close(fig)

    return matrix


def plot_prediction_examples(images, y_test, y_pred, output_dir, correct=True):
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

    rng = np.random.default_rng(RANDOM_STATE)
    selected = rng.choice(indices, size=min(6, len(indices)), replace=False)

    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    fig.suptitle(title, fontsize=16, color=title_color, fontweight="bold")

    flat_axes = list(axes.flat)

    for ax, index in zip(flat_axes, selected):
        ax.imshow(images[index], interpolation="lanczos")
        ax.set_title(
            f"Actual: {CLASS_NAMES[y_test[index]]}\n"
            f"Predicted: {CLASS_NAMES[y_pred[index]]}",
            fontsize=9,
        )
        ax.axis("off")

    for ax in flat_axes[len(selected):]:
        ax.axis("off")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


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
    plt.close(fig)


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
    fig.savefig(
        output_dir / "execution_times.png",
        dpi=300,
        bbox_inches="tight",
    )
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
    parser.add_argument("--validation-size", type=float, default=0.20)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    output_dir = args.output_dir or (
        args.data_dir.parent
        / "visualization"
        / "3.RBF_PCA_validation"
    )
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
        print(f"  {class_name}: {count}")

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

    subtrain_indices, validation_indices = train_test_split(
        np.arange(len(y_train)),
        test_size=args.validation_size,
        random_state=43,
        stratify=y_train,
    )

    x_subtrain = x_train[subtrain_indices]
    y_subtrain = y_train[subtrain_indices]
    x_validation = x_train[validation_indices]
    y_validation = y_train[validation_indices]

    print("Training images:", x_train.shape)
    print("Testing images:", x_test.shape)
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

    candidates = [
        {"C": c_value, "gamma": gamma_value}
        for c_value in C_VALUES
        for gamma_value in GAMMA_VALUES
    ]
    candidate_results = []
    best_params = None
    best_validation_accuracy = -1.0
    search_start = time.perf_counter()

    for params in candidates:
        model = SVC(
            kernel="rbf",
            decision_function_shape="ovo",
            **params,
        )
        model, fit_time = timed(
            f"RBF SVM fit with {params}",
            lambda model=model: model.fit(x_subtrain_pca, y_subtrain),
        )
        validation_predictions, prediction_time = timed(
            f"Validation prediction with {params}",
            lambda model=model: model.predict(x_validation_pca),
        )
        validation_accuracy = accuracy_score(
            y_validation,
            validation_predictions,
        )
        candidate_results.append(
            (params, validation_accuracy, fit_time, prediction_time)
        )
        print(f"{params}: validation accuracy={validation_accuracy:.2%}")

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

    final_pca = PCA(n_components=0.90, svd_solver="full")
    x_train_pca, final_pca_time = timed(
        "Final PCA fit + training transform on all training images",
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

    final_model = SVC(
        kernel="rbf",
        decision_function_shape="ovo",
        **best_params,
    )
    final_model, final_fit_time = timed(
        "Final RBF SVM fit on all training images",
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

    matrix = plot_confusion_matrix(y_test, test_predictions, output_dir)
    plot_prediction_examples(
        test_images,
        y_test,
        test_predictions,
        output_dir,
        correct=True,
    )
    plot_prediction_examples(
        test_images,
        y_test,
        test_predictions,
        output_dir,
        correct=False,
    )
    plot_accuracies(train_accuracy, test_accuracy, output_dir)

    times = [
        load_time,
        search_time,
        tuning_pca_time,
        validation_pca_time,
        final_pca_time,
        test_pca_time,
        final_fit_time,
        train_prediction_time,
        test_prediction_time,
    ]
    plot_times(times, output_dir)

    results = [
        "RBF SVM with PCA and validation-based parameter selection",
        f"Total images: {len(labels)}",
        f"Class count: {len(CLASS_NAMES)}",
        f"Image size: {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]} RGB",
        "Pixel scaling: divide by 255",
        f"Train/test split: {1 - args.test_size:.0%}/{args.test_size:.0%}",
        f"Validation split of training data: {args.validation_size:.0%}",
        f"C values tested: {C_VALUES}",
        f"Gamma values tested: {GAMMA_VALUES}",
        f"Combinations tested: {len(candidates)}",
        f"Selected C: {best_params['C']}",
        f"Selected gamma: {best_params['gamma']}",
        f"Best validation accuracy: {best_validation_accuracy:.2%}",
        f"Final training accuracy: {train_accuracy:.2%}",
        f"Final test accuracy: {test_accuracy:.2%}",
        f"Tuning PCA components: {tuning_pca.n_components_}",
        (
            "Tuning PCA variance retained: "
            f"{tuning_pca.explained_variance_ratio_.sum():.4%}"
        ),
        f"Final PCA components: {final_pca.n_components_}",
        (
            "Final PCA variance retained: "
            f"{final_pca.explained_variance_ratio_.sum():.4%}"
        ),
        f"Training images: {len(train_indices)}",
        f"Test images: {len(test_indices)}",
        "",
        "Images per class:",
    ]

    for class_name, count in zip(CLASS_NAMES, class_counts):
        results.append(f"  {class_name}: {count}")

    results.extend(
        [
            "",
            "Execution times (seconds):",
            f"Loading and scaling: {load_time:.2f}",
            f"Parameter search: {search_time:.2f}",
            f"Tuning PCA: {tuning_pca_time:.2f}",
            f"Validation PCA transform: {validation_pca_time:.2f}",
            f"Final PCA: {final_pca_time:.2f}",
            f"Test PCA transform: {test_pca_time:.2f}",
            f"Final SVM training: {final_fit_time:.2f}",
            f"Training prediction: {train_prediction_time:.2f}",
            f"Test prediction: {test_prediction_time:.2f}",
            "",
            "Validation results for each parameter combination:",
        ]
    )

    for params, score, fit_time, prediction_time in candidate_results:
        results.append(
            f"{params}: validation accuracy={score:.2%}, "
            f"fit time={fit_time:.2f} sec, "
            f"prediction time={prediction_time:.2f} sec"
        )

    results.extend(
        [
            "",
            "Test confusion matrix (rows=true, columns=predicted):",
            " " + " ".join(f"{name:>20}" for name in CLASS_NAMES),
        ]
    )

    for class_name, row in zip(CLASS_NAMES, matrix):
        results.append(
            f"{class_name:>20} "
            + " ".join(f"{value:20d}" for value in row)
        )

    (output_dir / "results.txt").write_text(
        "\n".join(results),
        encoding="utf-8",
    )

    print(f"Visualizations and results saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()