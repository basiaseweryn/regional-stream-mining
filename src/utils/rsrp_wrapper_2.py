import math
from river import ensemble
from typing import Union


class RSRPClassifier:
    """
    Regional Streaming Random Patches.

    A wrapper for a dictionary of `river.ensemble.SRPClassifier` models, one per region.
    Each regional model has a dynamically scaled online bagging lambda:
        lam_r = base_lam * weight_fn(distance(x, region_center))

    Main prediction (predict_one / predict_proba_one) comes from the nearest
    regional model (weighted_prediction=False) or is a weighted combination
    of all regional models (weighted_prediction=True).

    Regional model training is omitted for observations that met at least one of the
    conditions defined below:
        - d > max_learn_distance  (too far from the region center)
        - w < min_learn_weight    (weight too low after weight_fn calculation)
    This filtering mechanism ensures that spatially distant data points do not influence 
    the training of the regional ensemble, thereby explicitly accounting for spatial 
    non-stationarity in the data stream.
    """

    def __init__(
        self,
        regions: dict,                               # {"Warsaw": (lat, lon), ...}
        weight_fn=None,                              # f(distance) -> weight in [0, 1]
        lam: float = 6.0,
        max_learn_distance: Union[float, None] = None,  # above -> no learning
        min_learn_weight: Union[float, None] = None,    # below -> no learning
        weighted_prediction: bool = False,           # False: nearest model; True: weighted sum of all models
        seed=None,
        coordinates_as_features: bool = False,
        **srp_kwargs,
    ):
        if not regions:
            raise ValueError("`regions` must contain at least one region.")

        self.regions = regions
        self.lam = lam
        self.weight_fn = weight_fn or (lambda d: 1 / math.sqrt(d + 1))
        self.max_learn_distance = max_learn_distance
        self.min_learn_weight = min_learn_weight
        self.weighted_prediction = weighted_prediction
        self.seed = seed
        self.coordinates_as_features = coordinates_as_features
        self.srp_kwargs = srp_kwargs

        self.models = {
            r: ensemble.SRPClassifier(
                lam=lam,
                seed=seed,
                **srp_kwargs,
            )
            for r in regions
        }

        # Counters
        self.n_seen = 0
        self.region_n_learned = {r: 0 for r in regions}

    def _distance(self, x, coords):
        lat, lon = x["lat"], x["lon"]
        r_lat, r_lon = coords
        return math.sqrt((lat - r_lat) ** 2 + (lon - r_lon) ** 2)

    def _distances(self, x):
        """Dict {region: distance} for a given observation."""
        return {r: self._distance(x, coords) for r, coords in self.regions.items()}

    def _weights(self, x):
        """Dict {region: weight} — weights based on distances."""
        return {r: self.weight_fn(d) for r, d in self._distances(x).items()}

    def _nearest_region(self, x):
        dists = self._distances(x)
        return min(dists, key=dists.get)

    def _filter_x(self, x):
        """Removes lat/lon from features if coordinates_as_features is False."""
        if self.coordinates_as_features:
            return x
        return {k: v for k, v in x.items() if k not in ("lat", "lon")}

    def predict_proba_one_model(self, x, region):
        """Probability from a specific regional model."""
        x_filtered = self._filter_x(x)
        return self.models[region].predict_proba_one(x_filtered)

    def predict_one_model(self, x, region):
        """Prediction from a specific regional model."""
        proba = self.predict_proba_one_model(x, region)
        return max(proba, key=proba.get) if proba else None

    def predict_proba_one(self, x):
        """
        Main prediction.

        weighted_prediction=False: probability from the nearest region's model.
        weighted_prediction=True:  weighted sum of probabilities of all models
                                   (weights = weight_fn(distance), normalized to 1).
        """
        if not self.weighted_prediction:
            return self.predict_proba_one_model(x, self._nearest_region(x))

        weights = self._weights(x)
        sum_w = sum(weights.values())
        if sum_w == 0:
            # Fallback: equal weights
            sum_w = len(self.regions)
            weights = {r: 1.0 for r in self.regions}

        combined: dict = {}
        x_filtered = self._filter_x(x)
        for r, model in self.models.items():
            w = weights[r] / sum_w
            proba = model.predict_proba_one(x_filtered)
            for cls, p in proba.items():
                combined[cls] = combined.get(cls, 0.0) + w * p
        return combined

    def predict_one(self, x):
        """Main prediction — class with the highest probability."""
        proba = self.predict_proba_one(x)
        return max(proba, key=proba.get) if proba else None

    def predict_all(self, x):
        """Predictions from all regional models: {region: y_pred}."""
        return {r: self.predict_one_model(x, r) for r in self.models}

    def predict_proba_all(self, x):
        """Probabilities from all regional models: {region: {cls: p}}."""
        return {r: self.predict_proba_one_model(x, r) for r in self.models}

    def learn_one(self, x, y):
        weights = self._weights(x)
        dists = self._distances(x)

        x_filtered = self._filter_x(x)

        for r, model in self.models.items():
            d = dists[r]
            w = weights[r]

            if self.max_learn_distance is not None and d > self.max_learn_distance:
                continue
            if self.min_learn_weight is not None and w < self.min_learn_weight:
                continue
            if w <= 0:
                continue

            lam_r = self.lam * w
            original_lam = model.lam
            model.lam = lam_r
            try:
                model.learn_one(x_filtered, y)
            finally:
                model.lam = original_lam

            self.region_n_learned[r] += 1

        self.n_seen += 1
        return self

    # diagnostics

    def __repr__(self):
        lines = [f"RSRPClassifier (n_seen={self.n_seen}, weighted_prediction={self.weighted_prediction})"]
        for r in self.regions:
            lines.append(f"  {r}: n_learned={self.region_n_learned[r]}")
        return "\n".join(lines)
