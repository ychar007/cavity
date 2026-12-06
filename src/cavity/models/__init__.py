"""Model dispatch and shared response scaling for GPR and MLP."""
import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import gpr, mlp


def candidates(method):
    return {"gpr": gpr.candidates, "mlp": mlp.candidates}[method]()


def fit_response(X, y, method, config, seed, max_iter):
    target_scaler = StandardScaler().fit(y.reshape(-1, 1))
    z = target_scaler.transform(y.reshape(-1, 1)).ravel()
    estimator = {"gpr": gpr.build_estimator, "mlp": mlp.build_estimator}[method](
        config, seed, max_iter
    )
    model = make_pipeline(StandardScaler(), estimator)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, z)
    messages = [str(w.message) for w in caught]
    return {"pipeline": model, "target_scaler": target_scaler, "warnings": messages}


def predict_response(model, X, with_std=False):
    pipeline, scaler = model["pipeline"], model["target_scaler"]
    if with_std:
        Xt = pipeline.steps[0][1].transform(X)
        z, std = pipeline.steps[-1][1].predict(Xt, return_std=True)
        return scaler.inverse_transform(z.reshape(-1, 1)).ravel(), std * scaler.scale_[0]
    z = pipeline.predict(X)
    return scaler.inverse_transform(z.reshape(-1, 1)).ravel()
