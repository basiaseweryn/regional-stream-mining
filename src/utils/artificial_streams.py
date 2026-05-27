import numpy as np
import random
import math

class SpatialSEAStream:
    """
    regions: dict {region_name: (lat, lon)}
    thresholds: dict {region_name: theta}
    drift_points: list of moments (point number) where drift is supposed to occur
    drift_thresholds: list of dicts (same structure as thresholds) with new thresholds for each region
    n_features: total number of features (excluding lat/lon)
    n_significant: how many of the features are relevant for the label generation (must be <= n_features)
    """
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


import math
import numpy as np


class MovingRBFStream:
    """
    n_centers: total number of hidden cluster centers
    n_classes: number of unique target labels
    std: radius of the blurring of the clusters (Gaussian standard deviation)
    drift_std: speed of the spatial drift applied to centers per step
    n_noise_features: number of additional pure noise features to generate

    This stream randomly selects a moving cluster center to act as a parent.
    It then samples coordinates around that center using a normal distribution.
    The final label is directly determined by the class assigned to that center.
    """

    def __init__(
        self,
        n_centers=5,
        n_classes=2,
        std=0.1,  # radius of the blurring of the clusters
        drift_std=0.01,  # "speed" of the spatial drift
        n_noise_features=0,  # number of additional pure noise features
        seed=None,
    ):
        self.n_centers = n_centers
        self.n_classes = n_classes
        self.std = std
        self.drift_std = drift_std
        self.n_noise_features = n_noise_features
        self.rng = np.random.default_rng(seed)

        # randomly sample the starting positions of the centers
        self.centers = self.rng.uniform(0, 1, (n_centers, 2))

        # each center is assigned a class
        self.center_classes = self.rng.integers(0, n_classes, n_centers)
        self.t = 0

    def _update_centers(self):
        # spatial drift
        drift = self.rng.normal(0, self.drift_std, size=self.centers.shape)
        self.centers += drift

        # centers don't escape the map
        self.centers = np.clip(self.centers, 0, 1)

    def next_instance(self):
        self._update_centers()

        # randomly sample a center that will "generate" a new point
        idx = self.rng.integers(0, self.n_centers)
        chosen_center = self.centers[idx]

        # generate lat/lon from a normal distribution around the chosen center
        lat, lon = self.rng.normal(loc=chosen_center, scale=self.std)

        # generate useless features as noise (to make it harder for the model)
        x1, x2 = self.rng.uniform(0, 1, 2)

        # the label is the class assigned to the chosen center
        y = int(self.center_classes[idx])

        # initialize the output dictionary with core features
        features = {
            "x1": float(x1),
            "x2": float(x2),
            "lat": float(lat),
            "lon": float(lon),
        }

        # generate additional pure noise features dynamically if requested
        for i in range(3, 3 + self.n_noise_features):
            features[f"x{i}"] = float(self.rng.uniform(0, 1))

        self.t += 1
        return features, y

    def stream(self, n_samples=None):
        i = 0
        while n_samples is None or i < n_samples:
            yield self.next_instance()
            i += 1


class AdvancedMovingRBFStream:
    """
    n_centers: total number of hidden cluster centers
    n_classes: number of unique target labels
    std: radius of the blurring of the clusters (Gaussian standard deviation)
    drift_std: speed of the spatial drift applied to centers per step
    n_features: total number of non-spatial features (automatically adjusted to a multiple of 3)

    This stream generates a complex high-dimensional feature space split equally into:
    1/3 Pure random noise features
    1/3 Spatial noise masking features (each using a different spatial transformation)
    1/3 Temporal noise drift features (each converging to the label at a different speed)
    """

    def __init__(
        self,
        n_centers=5,
        n_classes=2,
        std=0.1,  # radius of the blurring of the clusters
        drift_std=0.01,  # "speed" of the spatial drift
        n_features=30,  # total non-spatial features (will round to multiple of 3)
        seed=None,
    ):
        self.n_centers = n_centers
        self.n_classes = n_classes
        self.std = std
        self.drift_std = drift_std

        # ensure n_features is a multiple of 3 and at least 3
        self.chunk_size = max(1, n_features // 3)
        self.n_features = self.chunk_size * 3

        self.rng = np.random.default_rng(seed)

        # randomly sample the starting positions of the centers
        self.centers = self.rng.uniform(0, 1, (n_centers, 2))

        # each center is assigned a class
        self.center_classes = self.rng.integers(0, n_classes, n_centers)
        self.t = 0

    def _update_centers(self):
        # spatial drift
        drift = self.rng.normal(0, self.drift_std, size=self.centers.shape)
        self.centers += drift

        # centers don't escape the map
        self.centers = np.clip(self.centers, 0, 1)

    def next_instance(self):
        self._update_centers()

        # randomly sample a center that will "generate" a new point
        idx = self.rng.integers(0, self.n_centers)
        chosen_center = self.centers[idx]

        # generate lat/lon from a normal distribution around the chosen center
        lat, lon = self.rng.normal(loc=chosen_center, scale=self.std)

        # the label is the class assigned to the chosen center
        y = int(self.center_classes[idx])

        features = {}
        current_idx = 1

        # group 1: uniform random noise (1/3 of features)
        for _ in range(self.chunk_size):
            features[f"x{current_idx}"] = float(self.rng.uniform(0, 1))
            current_idx += 1

        # group 2: spatial noise masking (1/3 of features - each different)
        for i in range(self.chunk_size):
            base_noise = self.rng.uniform(0, 1)

            # apply a unique mathematical transformation based on the feature loop index
            if i % 4 == 0:
                spatial_modifier = lat  # linear latitude dependency
            elif i % 4 == 1:
                spatial_modifier = lon  # linear longitude dependency
            elif i % 4 == 2:
                spatial_modifier = math.sin(lat * math.pi)  # non-linear wave
            else:
                spatial_modifier = (lat**2 + lon**2) / 2.0  # radial distance

            features[f"x{current_idx}"] = float(base_noise * spatial_modifier)
            current_idx += 1

        # GROUP 3: Temporal Noise Drift (1/3 of features - each different speed)
        for i in range(self.chunk_size):
            pure_noise = self.rng.uniform(0, 1)

            # each feature has a different time constant (denominator)
            # features shift to the true label at different moments in the stream
            time_constant = 2000.0 + (i * 2000.0)  # e.g., 2000, 4000, 6000...
            alpha = 1.0 - math.exp(-self.t / time_constant)

            features[f"x{current_idx}"] = float(
                ((1.0 - alpha) * pure_noise) + (alpha * y)
            )
            current_idx += 1

        # append the actual spatial features to the dictionary
        features["lat"] = float(lat)
        features["lon"] = float(lon)

        self.t += 1
        return features, y

    def stream(self, n_samples=None):
        i = 0
        while n_samples is None or i < n_samples:
            yield self.next_instance()
            i += 1