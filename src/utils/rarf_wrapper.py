import math
from river import forest
from river.utils.random import poisson


class RARFClassifier:

    def __init__(
        self,
        regions: dict,               # {"Warsaw": (lat, lon), ...}
        weight_fn=None,
        lambda_value=6,
        seed=None,
        **arf_kwargs
    ):
        self.regions = regions
        self.lambda_value = lambda_value
        #weight function
        self.weight_fn = weight_fn or (lambda d: math.exp(-d))
        
        self.models = {
            r: forest.ARFClassifier(
                lambda_value=lambda_value,  # bazowa wartość
                seed=seed,
                **arf_kwargs
            )
            for r in regions
        }
        
    def _distance(self, x, coords):
        #euclidean distance
        lat, lon = x["lat"], x["lon"]
        r_lat, r_lon = coords
        return math.sqrt((lat - r_lat)**2 + (lon - r_lon)**2)
    
    def learn_one(self, x, y):
        for r, model in self.models.items():
            d = self._distance(x, self.regions[r])
            w = self.weight_fn(d)
            if w <= 0:
                continue
            lambda_r = self.lambda_value * w
            k = poisson(rate=lambda_r)
            if k > 0:
                model.learn_one(x, y, w=k)
     
    def predict_proba_one(self, x):
        agg = {}
        for r, model in self.models.items():
            d = self._distance(x, self.regions[r])
            w = self.weight_fn(d)
            if w <= 0:
                continue
            proba = model.predict_proba_one(x)
            for cls, p in proba.items():
                agg[cls] = agg.get(cls, 0) + w * p

        total = sum(agg.values())
        if total > 0:
            return {k: v / total for k, v in agg.items()}
        return agg
    
    def predict_one(self, x):
        proba = self.predict_proba_one(x)
        return max(proba, key=proba.get) if proba else None
    
    
  