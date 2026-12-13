import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier


class MultilayerPerceptron:
    def __init__(self, hidden_layers=(128,), activation="relu", learning_rate=0.001,
                 batch_size=128, epochs=10):
        self.epochs = epochs
        self.model = MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            activation=activation,
            learning_rate_init=learning_rate,
            batch_size=batch_size,
            solver="adam",
            random_state=42,
        )
        self.losses = []
        self.train_accuracy = []
        self.val_accuracy = []

    def fit(self, x_train, y_train, x_val, y_val):
        self.losses = []
        self.train_accuracy = []
        self.val_accuracy = []
        for epoch in range(self.epochs):
            self.model.partial_fit(x_train, y_train, classes=np.arange(10))
            self.losses.append(self.model.loss_)
            self.train_accuracy.append(accuracy_score(y_train, self.predict(x_train)))
            self.val_accuracy.append(accuracy_score(y_val, self.predict(x_val)))
            print(f"Эпоха {epoch + 1}/{self.epochs}: loss={self.losses[-1]:.4f}, "
                  f"train={self.train_accuracy[-1]:.4f}, val={self.val_accuracy[-1]:.4f}")
        return self

    def predict(self, x):
        return self.model.predict(x)
