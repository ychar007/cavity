"""GPR/Kriging candidates and estimator construction."""
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def candidates():
    return [{"nu": 1.5}, {"nu": 2.5}]


def build_estimator(config, seed, max_iter):
    # Isotropic kernel avoids estimating 40 independent length scales on 100 shapes.
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=5.0, length_scale_bounds=(1e-2, 1e3), nu=config["nu"]
    ) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-8, 1))
    return GaussianProcessRegressor(
        kernel=kernel, alpha=1e-8, normalize_y=False,
        n_restarts_optimizer=0, random_state=seed,
    )
