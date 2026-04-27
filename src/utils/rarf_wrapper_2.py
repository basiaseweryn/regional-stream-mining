import math
from river import forest, metrics


class RARFClassifier:
    """
    Regional Adaptive Random Forest.

    A wrapper for a dictionary of `river.forest.ARFClassifier` models, one per region.
    Each regional model has a dynamically scaled online bagging lambda:
        lambda_r = base_lambda * weight_fn(distance(x, region_center))

    Main prediction (predict_one / predict_proba_one) comes from the nearest 
    regional model (weighted_prediction=False) or is a weighted combination 
    of all regional models (weighted_prediction=True).

    Predictions and updates of external metrics (region_accuracy, overall_accuracy)
    are performed for ALL models and EVERY observation (test-then-train).

    Regional model training is skipped if at least one of the following conditions is met:
        - d > max_learn_distance  (too far from the region center)
        - w < min_learn_weight    (weight too low after weight_fn calculation)
    This prevents internal ARF metrics (_metrics) from being "poisoned" by 
    distant observations — the regional model doesn't "fail the exam" for a point 
    it shouldn't be evaluated on.
    """

    def __init__(
        self,
        regions: dict,                          # {"Warsaw": (lat, lon), ...}
        weight_fn=None,                         # f(distance) -> weight in [0, 1]
        lambda_value: int = 6,
        max_learn_distance: float | None = None,  # above -> no learning
        min_learn_weight: float | None = None,    # below -> no learning
        weighted_prediction: bool = False,        # False: nearest model; True: weighted sum of all models
        seed=None,
        **arf_kwargs,
    ):
        if not regions:
            raise ValueError("`regions` must contain at least one region.")

        self.regions = regions
        self.lambda_value = lambda_value
        self.weight_fn = weight_fn or (lambda d: 1/math.sqrt(d+1))
        self.max_learn_distance = max_learn_distance
        self.min_learn_weight = min_learn_weight
        self.weighted_prediction = weighted_prediction
        self.seed = seed
        self.arf_kwargs = arf_kwargs

        self.models = {
            r: forest.ARFClassifier(
                lambda_value=lambda_value,
                seed=seed,
                **arf_kwargs,
            )
            for r in regions
        }

        # Metrics: one per region + one overall (nearest/weighted model prediction)
        self.region_accuracy = {r: metrics.Accuracy() for r in regions}
        self.overall_accuracy = metrics.Accuracy()

        # Counters
        self.n_seen = 0
        self.region_n_learned = {r: 0 for r in regions}

    # --------------------------------------------------------------------- #
    # geometry and weights
    # --------------------------------------------------------------------- #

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

    # --------------------------------------------------------------------- #
    # Prediction — single model
    # --------------------------------------------------------------------- #

    def predict_proba_one_model(self, x, region):
        """Probability from a specific regional model."""
        return self.models[region].predict_proba_one(x)

    def predict_one_model(self, x, region):
        """Prediction from a specific regional model."""
        proba = self.predict_proba_one_model(x, region)
        return max(proba, key=proba.get) if proba else None

    # --------------------------------------------------------------------- #
    # Prediction — public interface
    # --------------------------------------------------------------------- #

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
        for r, model in self.models.items():
            w = weights[r] / sum_w
            proba = model.predict_proba_one(x)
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

    # --------------------------------------------------------------------- #
    # Learning
    # --------------------------------------------------------------------- #

    def learn_one(self, x, y):
        # Predictions of ALL models — before training (test-then-train)
        per_region_preds = self.predict_all(x)

        # "Overall" prediction — consistent with weighted_prediction mode
        overall_pred = self.predict_one(x)


        # Update metrics for each model and the overall metric
        for r, y_pred in per_region_preds.items():
            self.region_accuracy[r].update(y, y_pred)
        self.overall_accuracy.update(y, overall_pred)

        # Regional learning — only models meeting both conditions
        weights = self._weights(x)
        dists = self._distances(x)

        for r, model in self.models.items():
            d = dists[r]
            w = weights[r]

            # If any constraint is exceeded -> no learning
            if self.max_learn_distance is not None and d > self.max_learn_distance:
                continue
            if self.min_learn_weight is not None and w < self.min_learn_weight:
                continue
            if w <= 0:
                continue

            # Change the lambda_value of each ARF itself
            lambda_r = self.lambda_value * w
            original_lambda = model.lambda_value
            model.lambda_value = lambda_r
            try:
                model.learn_one(x, y)
            finally:
                model.lambda_value = original_lambda

            self.region_n_learned[r] += 1

        self.n_seen += 1
        return self

    # --------------------------------------------------------------------- #
    # Diagnostics
    # --------------------------------------------------------------------- #

    def get_accuracies(self):
        """Returns a dict with overall and per-region accuracy (as floats)."""
        return {
            "overall": self.overall_accuracy.get(),
            "regions": {r: self.region_accuracy[r].get() for r in self.regions},
        }

    def __repr__(self):
        accs = self.get_accuracies()
        lines = [f"RARFClassifier (n_seen={self.n_seen}, weighted_prediction={self.weighted_prediction})"]
        lines.append(f"  overall accuracy: {accs['overall']:.4f}")
        for r in self.regions:
            lines.append(
                f"  {r}: acc={accs['regions'][r]:.4f}  "
                f"n_learned={self.region_n_learned[r]}"
            )
        return "\n".join(lines)