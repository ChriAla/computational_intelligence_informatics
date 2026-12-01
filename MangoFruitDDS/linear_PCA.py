import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


DATA_DIR = Path(
    r"C:\Users\User\ChrisAla\AI Master\υπολογιστική νοημοσύνη\ergasia 1"
    r"\MangoFruitDDS\SenMangoFruitDDS_original"
)
OUTPUT_DIR = Path(
    r"C:\Users\User\ChrisAla\AI Master\υπολογιστική νοημοσύνη\ergasia 1"
    r"\MangoFruitDDS\visualization\2.Linear_PCA_validation"
)

IMAGE_SIZE = (32, 32)
C_VALUES = [0.1, 1, 3, 10]
RANDOM_STATE = 42
VALIDATION_RANDOM_STATE = 43


def load_dataset(data_dir):
    class_names = sorted(
        folder.name for folder in data_dir.iterdir() if folder.is_dir()
    )
    images = []
    labels = []
    image_paths = []

    for label, class_name in enumerate(class_names):
        class_dir = data_dir / class_name

        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            try:
                with Image.open(image_path) as image:
                    image = image.convert("RGB").resize(IMAGE_SIZE)
                    images.append(np.asarray(image, dtype=np.float32).reshape(-1) / 255.0)
                    labels.append(label)
                    image_paths.append(image_path)
            except Exception as error:
                print(f"Could not load {image_path}: {error}")

    return (
        np.asarray(images, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        class_names,
        image_paths,
    )


def save_accuracy_plot(train_accuracy, test_accuracy, output_dir):
    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.bar(
        ["Training", "Test"],
        [train_accuracy, test_accuracy],
        color=["#4c78a8", "#f58518"],
        width=0.55,
    )

    ax.set_title("Linear SVM with PCA - Accuracy")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_yticklabels([f"{value:.0%}" for value in np.linspace(0, 1, 6)])
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, value in zip(bars, [train_accuracy, test_accuracy]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(value + 0.025, 1.02),
            f"{value:.2%}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_dir / "training_test_accuracy.png", dpi=200)
    plt.close(fig)


def save_confusion_matrix(y_true, y_pred, class_names, output_dir):
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
    )
    fig, ax = plt.subplots(figsize=(12, 10))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names,
    )
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=True)
    ax.set_title("Confusion Matrix - Linear SVM with PCA")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    return matrix


def save_prediction_examples(
    images,
    y_true,
    y_pred,
    image_paths,
    class_names,
    output_dir,
    correct=True,
):
    indices = np.flatnonzero(y_true == y_pred) if correct else np.flatnonzero(y_true != y_pred)
    title = "Six Correct Predictions" if correct else "Six Incorrect Predictions"
    color = "#147d4e" if correct else "#b92318"
    filename = "correct_predictions.png" if correct else "incorrect_predictions.png"

    rng = np.random.default_rng(RANDOM_STATE)
    if len(indices) > 6:
        indices = rng.choice(indices, size=6, replace=False)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for ax in axes:
        ax.axis("off")

    for ax, index in zip(axes, indices):
        image = np.asarray(
            Image.open(image_paths[index]).convert("RGB").resize(IMAGE_SIZE)
        )
        ax.imshow(image)
        ax.set_title(
            f"Actual: {class_names[y_true[index]]}\n"
            f"Predicted: {class_names[y_pred[index]]}",
            fontsize=11,
        )
        ax.axis("off")

    fig.suptitle(title, fontsize=20, color=color, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_dir / filename, dpi=200)
    plt.close(fig)


def save_execution_times(times, output_dir):
    labels = [
        "Loading, resizing and scaling",
        "PCA and SVM parameter search",
        "Final PCA fit and training transform",
        "Final PCA test transform",
        "Final Linear SVM fit",
        "Training prediction",
        "Test prediction",
    ]
    values = [
        times["loading"],
        times["parameter_search"],
        times["final_pca_train"],
        times["final_pca_test"],
        times["final_svm_fit"],
        times["training_prediction"],
        times["test_prediction"],
    ]

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(labels, values, color=plt.cm.tab10.colors[:len(labels)])
    ax.set_title("Linear SVM with PCA - Execution Times")
    ax.set_xlabel("Time (minutes)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, value in zip(bars, values):
        ax.text(
            value + max(values) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f} min",
            va="center",
        )

    fig.tight_layout()
    fig.savefig(output_dir / "execution_times.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    X, y, class_names, image_paths = load_dataset(args.data_dir)
    loading_time = time.perf_counter() - start

    if len(X) == 0:
        raise ValueError(f"No images found in {args.data_dir}")

    X_train, X_test, y_train, y_test, paths_train, paths_test = train_test_split(
        X,
        y,
        image_paths,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_subtrain, X_validation, y_subtrain, y_validation = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=VALIDATION_RANDOM_STATE,
        stratify=y_train,
    )

    start = time.perf_counter()
    validation_results = []

    for c_value in C_VALUES:
        pca = PCA(n_components=0.90, svd_solver="full")
        X_subtrain_pca = pca.fit_transform(X_subtrain)
        X_validation_pca = pca.transform(X_validation)

        model = SVC(
            kernel="linear",
            C=c_value,
            decision_function_shape="ovo",
        )
        model.fit(X_subtrain_pca, y_subtrain)
        validation_predictions = model.predict(X_validation_pca)
        validation_accuracy = accuracy_score(y_validation, validation_predictions)
        validation_results.append((c_value, validation_accuracy))

    parameter_search_time = time.perf_counter() - start
    best_c = max(validation_results, key=lambda result: result[1])[0]

    start = time.perf_counter()
    final_pca = PCA(n_components=0.90, svd_solver="full")
    X_train_pca = final_pca.fit_transform(X_train)
    final_pca_train_time = time.perf_counter() - start

    start = time.perf_counter()
    X_test_pca = final_pca.transform(X_test)
    final_pca_test_time = time.perf_counter() - start

    start = time.perf_counter()
    final_model = SVC(
        kernel="linear",
        C=best_c,
        decision_function_shape="ovo",
    )
    final_model.fit(X_train_pca, y_train)
    final_svm_fit_time = time.perf_counter() - start

    start = time.perf_counter()
    train_predictions = final_model.predict(X_train_pca)
    training_prediction_time = time.perf_counter() - start

    start = time.perf_counter()
    test_predictions = final_model.predict(X_test_pca)
    test_prediction_time = time.perf_counter() - start

    train_accuracy = accuracy_score(y_train, train_predictions)
    test_accuracy = accuracy_score(y_test, test_predictions)

    matrix = save_confusion_matrix(
        y_test,
        test_predictions,
        class_names,
        args.output_dir,
    )
    save_accuracy_plot(train_accuracy, test_accuracy, args.output_dir)
    save_prediction_examples(
        X_test,
        y_test,
        test_predictions,
        paths_test,
        class_names,
        args.output_dir,
        correct=True,
    )
    save_prediction_examples(
        X_test,
        y_test,
        test_predictions,
        paths_test,
        class_names,
        args.output_dir,
        correct=False,
    )

    times = {
        "loading": loading_time,
        "parameter_search": parameter_search_time,
        "final_pca_train": final_pca_train_time,
        "final_pca_test": final_pca_test_time,
        "final_svm_fit": final_svm_fit_time,
        "training_prediction": training_prediction_time,
        "test_prediction": test_prediction_time,
    }
    save_execution_times(times, args.output_dir)

    results_path = args.output_dir / "results.txt"
    with results_path.open("w", encoding="utf-8") as file:
        file.write("Linear SVM with PCA and validation\n")
        file.write(f"Dataset: {args.data_dir}\n")
        file.write(f"Total images: {len(X)}\n")
        file.write(f"Classes: {', '.join(class_names)}\n")
        file.write(f"Training images: {len(X_train)}\n")
        file.write(f"Test images: {len(X_test)}\n")
        file.write(f"Subtraining images: {len(X_subtrain)}\n")
        file.write(f"Validation images: {len(X_validation)}\n")
        file.write(f"Image size: {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}\n")
        file.write("PCA: 90% explained variance, svd_solver=full\n")
        file.write(f"C values: {C_VALUES}\n")
        file.write("Validation accuracy by C:\n")

        for c_value, validation_accuracy in validation_results:
            file.write(f"  C={c_value}: {validation_accuracy:.4%}\n")

        file.write(f"Selected C: {best_c}\n")
        file.write(f"PCA components: {final_pca.n_components_}\n")
        file.write(
            f"Explained variance ratio sum: "
            f"{final_pca.explained_variance_ratio_.sum():.4%}\n"
        )
        file.write(f"Training accuracy: {train_accuracy:.4%}\n")
        file.write(f"Test accuracy: {test_accuracy:.4%}\n")
        file.write("Execution times (seconds):\n")

        for name, seconds in times.items():
            file.write(f"  {name}: {seconds:.4f}\n")

        file.write("Confusion matrix (rows=true, columns=predicted):\n")
        file.write(f"Classes: {class_names}\n")
        file.write(np.array2string(matrix))

    print(f"Selected C: {best_c}")
    print(f"Training accuracy: {train_accuracy:.4%}")
    print(f"Test accuracy: {test_accuracy:.4%}")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()