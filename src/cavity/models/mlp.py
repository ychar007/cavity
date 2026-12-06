"""Small CPU MLP candidates and estimator construction."""
from sklearn.neural_network import MLPRegressor


def candidates():
    return [
        {"hidden": [8], "alpha": 0.1},
        {"hidden": [8], "alpha": 1.0},
        {"hidden": [16], "alpha": 1.0},
    ]


def build_estimator(config, seed, max_iter):
    return MLPRegressor(
        hidden_layer_sizes=tuple(config["hidden"]), activation="tanh",
        solver="lbfgs", alpha=config["alpha"], max_iter=max_iter,
        max_fun=max(15000, max_iter * 20), random_state=seed,
    )
