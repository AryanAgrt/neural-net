"""Train a small network to learn y = 2x + 1."""

import numpy as np

from lib import NeuralNetwork


def main():
    inputs = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
    targets = np.array([[-3.0], [-1.0], [1.0], [3.0], [5.0]])

    network = NeuralNetwork(
        arc=[1, 1],
        activators=["linear"],
        seed=7,
        lr=0.05,
    )

    network.fit(inputs, targets, batch_size=len(inputs), epochs=30)
    predictions = network.predict(inputs)

    print("\nPredictions after training:")
    for input_row, target_row, prediction_row in zip(inputs, targets, predictions):
        print(
            f"x={input_row[0]: .1f}  "
            f"target={target_row[0]: .1f}  "
            f"prediction={prediction_row[0]: .3f}"
        )


if __name__ == "__main__":
    main()
