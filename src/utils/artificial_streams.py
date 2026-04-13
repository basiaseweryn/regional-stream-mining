import numpy as np

class SpatialSEAStream:
    def __init__(
        self,
        regions,
        thresholds,
        drift_points=None,
        drift_thresholds=None,
        seed=None
    ):
        """
        regions: dict {region_name: (lat, lon)}
        thresholds: dict {region_name: theta}
        drift_points: list of moments (point number) where drift is supposed to occur
        drift_thresholds: list of dicts (same structure as thresholds) with new thresholds for each region
        """
        self.regions = regions
        self.thresholds = thresholds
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
    def update_drift(self):
        if self.t in self.drift_points:
            #our current step is where a drift is supposed to happen
            idx = self.drift_points.index(self.t) #which drift is it
            self.thresholds = self.drift_thresholds[idx] #what new thresold values do we apply

    def next_instance(self):
        self.update_drift()
        #sampling the features of the new point
        x1, x2, lat, lon = self.rng.uniform(0, 1, 4)
        #generating the label for the new point
        r = self.get_closest_region(lat, lon)
        theta = self.thresholds[r]
        y = 1 if (x1 + x2 > theta) else 0
        self.t += 1
        return {
            "x1": x1,
            "x2": x2,
            "lat": lat,
            "lon": lon
        }, y
    def stream(self, n_samples=None):
        i = 0
        while n_samples is None or i < n_samples:
            yield self.next_instance()
            i += 1