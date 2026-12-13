import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

from multilayer_perceptron import MultilayerPerceptron

DATA = Path("data/mnist.npz")
OUTPUT = Path("results")


def load_data():
    if not DATA.exists():
        raise FileNotFoundError(f"Файл {DATA} не найден.")
    with np.load(DATA) as data:
        x = data["x_train"].reshape(-1, 784).astype(np.float32) / 255
        y = data["y_train"]
        x_test = data["x_test"].reshape(-1, 784).astype(np.float32) / 255
        y_test = data["y_test"]
    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y)
    return x_train, x_val, x_test, y_train, y_val, y_test


def configurations():
    return [
        ("baseline", {}),
        ("two_layers", {"hidden_layers": (128, 64)}),
        ("wide", {"hidden_layers": (256,)}),
        ("logistic", {"activation": "logistic"}),
        ("tanh", {"activation": "tanh"}),
        ("learning_rate_low", {"learning_rate": 0.0001}),
        ("batch_large", {"batch_size": 512}),
        ("epochs_5", {"epochs": 5}),
        ("epochs_15", {"epochs": 15}),
    ]


def custom_configuration():
    layers = input("Нейроны в скрытых слоях через запятую [128]: ").strip() or "128"
    activation = input("Активация relu/logistic/tanh [relu]: ").strip().lower() or "relu"
    rate = float(input("Скорость обучения [0.001]: ").strip() or "0.001")
    batch = int(input("Размер пакета [128]: ").strip() or "128")
    epochs = int(input("Количество эпох [10]: ").strip() or "10")
    layers = tuple(int(size.strip()) for size in layers.split(","))
    if (not layers or any(size <= 0 for size in layers) or
            activation not in ("relu", "logistic", "tanh") or
            not np.isfinite(rate) or rate <= 0 or batch <= 0 or epochs <= 0):
        raise ValueError("Проверьте параметры модели")
    return ("custom", {"hidden_layers": layers, "activation": activation,
                       "learning_rate": rate, "batch_size": batch, "epochs": epochs})


def plot_results(model, histories, x_test, y_test, predicted):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(np.arange(1, model.epochs + 1), model.losses)
    axes[0].set(title="Loss на обучении", xlabel="Эпоха", ylabel="Loss")
    axes[1].plot(np.arange(1, model.epochs + 1), model.train_accuracy, label="Обучение")
    axes[1].plot(np.arange(1, model.epochs + 1), model.val_accuracy, label="Валидация")
    axes[1].set(title="Accuracy", xlabel="Эпоха", ylabel="Accuracy")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT / "learning_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, loss, accuracy in histories:
        axes[0].plot(np.arange(1, len(loss) + 1), loss, label=name)
        axes[1].plot(np.arange(1, len(accuracy) + 1), accuracy, label=name)
    axes[0].set(title="Loss на обучении", xlabel="Эпоха", ylabel="Loss")
    axes[1].set(title="Accuracy на валидации", xlabel="Эпоха", ylabel="Accuracy")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUTPUT / "experiments.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(y_test, predicted, labels=np.arange(10),
                                            cmap="Blues", colorbar=False, ax=ax)
    ax.set(title="Матрица ошибок", xlabel="Предсказанный класс", ylabel="Истинный класс")
    fig.tight_layout()
    fig.savefig(OUTPUT / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 8, figsize=(14, 4))
    rng = np.random.default_rng(42)
    for row, correct in enumerate((True, False)):
        indices = rng.permutation(np.flatnonzero((y_test == predicted) == correct))[:8]
        for col, ax in enumerate(axes[row]):
            ax.axis("off")
            if col < len(indices):
                i = indices[col]
                ax.imshow(x_test[i].reshape(28, 28), cmap="gray")
                ax.set_title(f"Истина: {y_test[i]}\nПрогноз: {predicted[i]}")
    fig.suptitle("Правильные предсказания (сверху) и ошибки (снизу)")
    fig.tight_layout()
    fig.savefig(OUTPUT / "examples.png", dpi=150)
    plt.close(fig)


def main():
    choice = input("1 — готовые эксперименты, 2 — своя модель: ").strip() or "1"
    if choice not in ("1", "2"):
        print("Введите 1 или 2")
        return
    configs = configurations() if choice == "1" else [custom_configuration()]
    x_train, x_val, x_test, y_train, y_val, y_test = load_data()
    print(f"Обучение: {len(y_train)}, валидация: {len(y_val)}, тест: {len(y_test)}")
    histories, results = [], []
    best_model, best_accuracy, best_name = None, -1, ""
    for name, settings in configs:
        print(f"\nМодель {name}: {settings}")
        model = MultilayerPerceptron(**settings).fit(x_train, y_train, x_val, y_val)
        val_accuracy = model.val_accuracy[-1]
        results.append((name, model.losses[-1], model.train_accuracy[-1], val_accuracy))
        histories.append((name, model.losses, model.val_accuracy))
        if val_accuracy > best_accuracy:
            best_model, best_accuracy, best_name = model, val_accuracy, name
    predicted = best_model.predict(x_test)

    print("\nСравнение моделей на последней эпохе:")
    print(f"{'Модель':20} {'Loss':>8} {'Train':>8} {'Validation':>10}")
    for name, loss, train, val in results:
        print(f"{name:20} {loss:8.4f} {train:8.4f} {val:10.4f}")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predicted, average="macro", zero_division=0)
    print(f"\nЛучшая модель по валидации: {best_name}")
    print(f"Тест: Accuracy={accuracy_score(y_test, predicted):.4f}, "
          f"Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f} (macro)")
    plot_results(best_model, histories, x_test, y_test, predicted)
    with (OUTPUT / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "loss", "train_accuracy", "val_accuracy"))
        writer.writerows(results)


if __name__ == "__main__":
    main()
