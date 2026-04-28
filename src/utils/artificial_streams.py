import numpy as np
import random

import numpy as np
import random

class SpatialSEAStream:
    def __init__(
        self,
        regions,
        thresholds,
        n_features=3,
        n_significant=None,
        drift_points=None,
        drift_thresholds=None,
        seed=None
    ):
        """
        regions: dict {region_name: (lat, lon)}
        thresholds: dict {region_name: theta}
        drift_points: list of moments (point number) where drift is supposed to occur
        drift_thresholds: list of dicts (same structure as thresholds) with new thresholds for each region
        n_features: total number of features (excluding lat/lon)
        n_significant: how many of the features are relevant for the label generation (must be <= n_features)
        """
        self.regions = regions
        self.thresholds = thresholds
        self.n_features = n_features
        self.n_significant = n_significant if ((n_significant is not None) 
                                            and (n_significant <= n_features)
                                            and (n_features >= 0)) else n_features
        self.drift_points = drift_points or []
        self.drift_thresholds = drift_thresholds or []
        self.rng = np.random.default_rng(seed)
        self.t = 0 #the current step
        
    def get_distance(self, p1, p2):
        #euclidian distance between two declared points
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def get_closest_region(self, lat, lon):
        point = (lat, lon)
        return min(
            self.regions,
            key=lambda r: self.get_distance(point, self.regions[r])
        )
    def _update_drift(self):
        if self.t in self.drift_points:
            #our current step is where a drift is supposed to happen
            idx = self.drift_points.index(self.t) #which drift is it
            self.thresholds = self.drift_thresholds[idx] #what new thresold values do we apply

    def next_instance(self):
        self._update_drift()
        #sampling the features of the new point
        # generate n_features + 2 (for lat and lon)
        all_vals = self.rng.uniform(0, 1, self.n_features + 2)
        features = all_vals[:self.n_features]
        lat, lon = all_vals[self.n_features:]

        #generating the label for the new point
        r = self.get_closest_region(lat, lon)
        theta = self.thresholds[r]
        
        # calculate sum using only the defined number of significant features
        relevant_sum = sum(features[:self.n_significant])
        y = 1 if (relevant_sum > theta) else 0
        
        # Build the feature dictionary dynamically
        x_dict = {f"x{i}": float(val) for i, val in enumerate(features)}
        x_dict["lat"] = float(lat)
        x_dict["lon"] = float(lon)
        
        self.t += 1
        return x_dict, y

    def stream(self, n_samples=None):
        i = 0
        while n_samples is None or i < n_samples:
            yield self.next_instance()
            i += 1
            

class MovingRBFStream:

    def __init__(
        self,
        n_centers=5,
        std=0.5,
        drift_std=0.01,
        seed=None
    ):
        self.n_centers = n_centers
        self.std = std
        self.drift_std = drift_std

        self.rng = np.random.default_rng(seed)

        self.centers = self.rng.uniform(0, 1, (n_centers, 2))
        self.t = 0

    def _update_centers(self):
        drift = self.rng.normal(
            0, self.drift_std,
            size=self.centers.shape
        )
        self.centers += drift

    def _closest_center(self, lat, lon):
        point = np.array([lat, lon])

        distances = np.linalg.norm(self.centers - point, axis=1)
        return int(np.argmin(distances))

    def next_instance(self):
        self._update_centers()
        x1, x2, lat, lon = self.rng.uniform(0, 1, 4)

        #label = najbliższy klaster
        y = self._closest_center(lat, lon)
        self.t += 1
        return {
            "x1": float(x1),
            "x2": float(x2),
            "lat": float(lat),
            "lon": float(lon)
        }, y

    def stream(self, n_samples=None):
        i = 0
        while n_samples is None or i < n_samples:
            yield self.next_instance()
            i += 1