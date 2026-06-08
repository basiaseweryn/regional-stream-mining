"""
Benchmark ARF / SRP vs RARF / RSRP on real ARFF streams.

    python experiments/real_streams_benchmark.py
"""

from __future__ import annotations

import json
import math
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

import arff
import numpy as np
from river import ensemble, forest
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.rarf_wrapper_2 import RARFClassifier
from src.utils.rsrp_wrapper_2 import RSRPClassifier

# =============================================================================
# CONFIG
# =============================================================================

DATASET_PATHS: Dict[str, str] = {
    "nyc_taxi": "data/taxi/nyc_taxi_stream_reduced.arff",
    "nhts": "data/nhts/nhts_reduced.arff",
    "nhts_filtered": "data/nhts/nhts_filtered.arff",
}

DATASET_META: Dict[str, Dict[str, Any]] = {
    "nyc_taxi": {
        "target": "is_high_demand",
        "lat": "lat",
        "lon": "lon",
        "exclude_features": set(),
        "max_samples": 10_000,
    },
    "nhts": {
        "target": "label",
        "lat": "lat",
        "lon": "lon",
        "exclude_features": set(),
        "max_samples": 10_000,
    },
    "nhts_filtered": {
        "target": "label",
        "lat": "lat",
        "lon": "lon",
        "exclude_features": set(),
        "max_samples": 10_000,
    },
}

REGION_PRESETS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "nyc_taxi": {
        "lower_manhattan": (40.721618, -73.996096),
        "midtown_manhattan": (40.751035, -73.985767),
        "upper_manhattan": (40.854667, -73.932906),
        "central_park": (40.780328, -73.967899),
        "harlem": (40.813824, -73.945552),
    },
    "nhts": {
        "down_west": (37.054487, -109.019891),
        "up_west": (44.539329, -104.403630),
        "down_east": (34.704675, -88.325777),
        "up_east": (41.830490, -80.845415),
    },
    "nhts_filtered": {
        "down_west": (37.054487, -109.019891),
        "up_west": (44.539329, -104.403630),
        "down_east": (34.704675, -88.325777),
        "up_east": (41.830490, -80.845415),
    },
}

EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "taxi_baselines_10": {
        "dataset": "nyc_taxi",
        "rolling_window": 500,
        "arf": {
            "n_models": 10,
            "seed": 420,
        },
        "srp": {
            "n_models": 10,
            "seed": 420,
        },
    },
    "taxi_baselines_12": {
        "dataset": "nyc_taxi",
        "rolling_window": 500,
        "arf": {
            "n_models": 12,
            "seed": 420,
        },
        "srp": {
            "n_models": 12,
            "seed": 420,
        },
    },
    "taxi_baselines_15": {
        "dataset": "nyc_taxi",
        "rolling_window": 500,
        "arf": {
            "n_models": 15,
            "seed": 420,
        },
        "srp": {
            "n_models": 15,
            "seed": 420,
        },
    },
    "taxi_experiment_1": {
        "dataset": "nyc_taxi",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": False,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 0.03) ** 2),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": False,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 0.03) ** 2),
            "n_models": 10,
            "seed": 420,
        },
    },
    "taxi_experiment_2": {
        "dataset": "nyc_taxi",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 0.03) ** 2),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 0.03) ** 2),
            "n_models": 10,
            "seed": 420,
        },
    },
    "taxi_experiment_3": {
        "dataset": "nyc_taxi",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 0.03) ** 2),
            "n_models": 3,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 0.03) ** 2),
            "n_models": 3,
            "seed": 420,
        },
    },
    "taxi_experiment_4": {
        "dataset": "nyc_taxi",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": False,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 0.09),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": False,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 0.09),
            "n_models": 10,
            "seed": 420,
        },
    },
    "taxi_experiment_5": {
        "dataset": "nyc_taxi",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 0.09),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 0.09),
            "n_models": 10,
            "seed": 420,
        },
    },
    "taxi_experiment_6": {
        "dataset": "nyc_taxi",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 0.09),
            "n_models": 3,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 0.09),
            "n_models": 3,
            "seed": 420,
        },
    },
    "taxi_experiment_7": {
        "dataset": "nyc_taxi",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": False,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 0.09),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": False,
            "min_learn_weight": 0.1,    
            "weight_fn": lambda d: math.exp(-d / 0.09),
            "n_models": 10,
            "seed": 420,
        },
    },
    "nhts_baselines_10": {
        "dataset": "nhts",
        "rolling_window": 500,
        "arf": {
            "n_models": 10,
            "seed": 420,
        },
        "srp": {
            "n_models": 10,
            "seed": 420,
        },
    },
    "nhts_baselines_12": {
        "dataset": "nhts",
        "rolling_window": 500,
        "arf": {
            "n_models": 12,
            "seed": 420,
        },
        "srp": {
            "n_models": 12,
            "seed": 420,
        },
    },
    "nhts_experiment_1": {
        "dataset": "nhts",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": False,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 12.0),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": False,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 12.0),
            "n_models": 10,
            "seed": 420,
        },
    },
    "nhts_experiment_2": {
        "dataset": "nhts",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 12.0),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 12.0),
            "n_models": 10,
            "seed": 420,
        },
    },
    "nhts_experiment_3": {
        "dataset": "nhts",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 12.0),
            "n_models": 3,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 12.0),
            "n_models": 3,
            "seed": 420,
        },
    },
    "nhts_experiment_4": {
        "dataset": "nhts",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": False,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": False,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 10,
            "seed": 420,
        },
    },
    "nhts_experiment_5": {
        "dataset": "nhts",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 10,
            "seed": 420,
        },
    },
    "nhts_experiment_6": {
        "dataset": "nhts",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 3,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 3,
            "seed": 420,
        },
    },
    "nhts_experiment_7": {
        "dataset": "nhts",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": False,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": False,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 10,
            "seed": 420,
        },
    },
    "nhts_filtered_baselines_10": {
        "dataset": "nhts_filtered",
        "rolling_window": 500,
        "arf": {
            "n_models": 10,
            "seed": 420,
        },
        "srp": {
            "n_models": 10,
            "seed": 420,
        },
    },
    "nhts_filtered_baselines_12": {
        "dataset": "nhts_filtered",
        "rolling_window": 500,
        "arf": {
            "n_models": 12,
            "seed": 420,
        },
        "srp": {
            "n_models": 12,
            "seed": 420,
        },
    },
    "nhts_filtered_experiment_1": {
        "dataset": "nhts_filtered",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": False,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 12.0),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": False,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 12.0),
            "n_models": 10,
            "seed": 420,
        },
    },
    "nhts_filtered_experiment_2": {
        "dataset": "nhts_filtered",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 12.0),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 12.0),
            "n_models": 10,
            "seed": 420,
        },
    },
    "nhts_filtered_experiment_3": {
        "dataset": "nhts_filtered",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 12.0),
            "n_models": 3,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-d / 12.0),
            "n_models": 3,
            "seed": 420,
        },
    },
    "nhts_filtered_experiment_4": {
        "dataset": "nhts_filtered",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": False,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": False,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 10,
            "seed": 420,
        },
    },
    "nhts_filtered_experiment_5": {
        "dataset": "nhts_filtered",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 10,
            "seed": 420,
        },
    },
    "nhts_filtered_experiment_6": {
        "dataset": "nhts_filtered",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 3,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": True,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 3,
            "seed": 420,
        },
    },
    "nhts_filtered_experiment_7": {
        "dataset": "nhts_filtered",
        "rolling_window": 500,
        "rarf": {
            "coordinates_as_features": True,
            "lambda_value": 6,
            "weighted_prediction": False,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 10,
            "seed": 420,
        },
        "rsrp": {
            "coordinates_as_features": True,
            "lam": 6.0,
            "weighted_prediction": False,
            "min_learn_weight": 0.1,
            "weight_fn": lambda d: math.exp(-(d / 25) ** 2),
            "n_models": 10,
            "seed": 420,
        },
    },
}

RESULTS_DIR = PROJECT_ROOT / "results" / "real_streams"


def iter_arff(dataset: str) -> Iterator[Tuple[Dict[str, Any], Any]]:
    meta = DATASET_META[dataset]
    path = PROJECT_ROOT / DATASET_PATHS[dataset]
    target = meta["target"]
    lat_key, lon_key = meta["lat"], meta["lon"]
    exclude = set(meta.get("exclude_features", [])) | {target, lat_key, lon_key}
    max_samples = meta.get("max_samples")

    with open(path, encoding="utf-8") as f:
        data = arff.load(f)

    names = [a[0] for a in data["attributes"]]
    features = [n for n in names if n not in exclude]

    for i, row in enumerate(data["data"]):
        if max_samples is not None and i >= max_samples:
            break
        row = dict(zip(names, row))
        raw_y = row[target]
        if isinstance(raw_y, (int, float)):
            y = int(raw_y)
        elif isinstance(raw_y, str) and raw_y.isdigit():
            y = int(raw_y)
        else:
            y = raw_y
        x = {n: row[n] for n in features}
        x["lat"] = float(row[lat_key])
        x["lon"] = float(row[lon_key])
        yield x, y


def run_experiment(name: str, exp: Dict[str, Any]) -> Path:
    dataset = exp["dataset"]
    meta = DATASET_META[dataset]
    regions = REGION_PRESETS[dataset]
    window = exp.get("rolling_window", 200)

    def drop_coords(x: Dict[str, Any], keep: bool) -> Dict[str, Any]:
        if keep:
            return x
        return {k: v for k, v in x.items() if k not in ("lat", "lon")}

    arf = srp = rarf = rsrp = None
    arf_coords = srp_coords = True

    if "arf" in exp:
        arf_cfg = dict(exp["arf"])
        arf_coords = arf_cfg.pop("coordinates_as_features", True)
        arf = forest.ARFClassifier(**arf_cfg)
    if "srp" in exp:
        srp_cfg = dict(exp["srp"])
        srp_coords = srp_cfg.pop("coordinates_as_features", True)
        srp = ensemble.SRPClassifier(**srp_cfg)
    if "rarf" in exp:
        rarf = RARFClassifier(regions=regions, **dict(exp["rarf"]))
    if "rsrp" in exp:
        rsrp = RSRPClassifier(regions=regions, **dict(exp["rsrp"]))

    keys = []
    if arf is not None:
        keys.append("arf")
    if srp is not None:
        keys.append("srp")
    if rarf is not None:
        keys.append("rarf")
        keys += [f"rarf_{r}" for r in regions]
    if rsrp is not None:
        keys.append("rsrp")
        keys += [f"rsrp_{r}" for r in regions]

    buffers = {k: deque(maxlen=window) for k in keys}
    rolling: Dict[str, list] = {k: [] for k in keys}
    cumulative: Dict[str, list] = {k: [] for k in keys}
    correct = {k: 0 for k in keys}
    n = 0

    stream = iter_arff(dataset)
    total = meta.get("max_samples")
    for x, y in tqdm(stream, total=total, desc=name):
        n += 1
        preds: Dict[str, Any] = {}

        if arf is not None:
            preds["arf"] = arf.predict_one(drop_coords(x, arf_coords))
        if srp is not None:
            preds["srp"] = srp.predict_one(drop_coords(x, srp_coords))
        if rarf is not None:
            preds["rarf"] = rarf.predict_one(x)
            for r in regions:
                preds[f"rarf_{r}"] = rarf.predict_one_model(x, r)
        if rsrp is not None:
            preds["rsrp"] = rsrp.predict_one(x)
            for r in regions:
                preds[f"rsrp_{r}"] = rsrp.predict_one_model(x, r)

        for k, y_pred in preds.items():
            hit = y_pred is not None and y_pred == y
            buffers[k].append(int(hit))
            if hit:
                correct[k] += 1
            rolling[k].append(float(np.mean(buffers[k])))
            cumulative[k].append(correct[k] / n)

        if arf is not None:
            arf.learn_one(drop_coords(x, arf_coords), y)
        if srp is not None:
            srp.learn_one(drop_coords(x, srp_coords), y)
        if rarf is not None:
            rarf.learn_one(x, y)
        if rsrp is not None:
            rsrp.learn_one(x, y)

    final_rolling = {k: rolling[k][-1] for k in keys}
    final_cumulative = {k: correct[k] / n for k in keys}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RESULTS_DIR / dataset / name
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"{name}_{stamp}"

    config = {}
    for key, val in exp.items():
        if key in ("arf", "srp", "rarf", "rsrp") and isinstance(val, dict):
            config[key] = {k: repr(v) if callable(v) else v for k, v in val.items()}
        else:
            config[key] = val

    region_n_learned = {}
    if rarf is not None:
        region_n_learned["rarf"] = dict(rarf.region_n_learned)
    if rsrp is not None:
        region_n_learned["rsrp"] = dict(rsrp.region_n_learned)

    summary = {
        "experiment_name": name,
        "dataset": dataset,
        "regions": {k: list(v) for k, v in regions.items()},
        "n_instances": n,
        "rolling_window": window,
        "final_rolling_accuracy": final_rolling,
        "final_cumulative_accuracy": final_cumulative,
        "region_n_learned": region_n_learned,
        "config": config,
        "saved_at_utc": stamp,
    }
    with open(base.with_suffix(".summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    np.savez_compressed(
        base.with_suffix(".rolling_acc.npz"),
        **{k: np.asarray(v) for k, v in rolling.items()},
    )
    np.savez_compressed(
        base.with_suffix(".cumulative_acc.npz"),
        **{k: np.asarray(v) for k, v in cumulative.items()},
    )

    print(f"[{name}] n={n} -> {base}.summary.json")
    for label, acc in final_rolling.items():
        print(f"  {label} rolling={acc:.4f}  cumulative={final_cumulative[label]:.4f}")
    return base


def main() -> None:
    # here we run all experiments that use the "nhts_filtered" dataset
    for name, exp in EXPERIMENTS.items():
        dataset = exp.get("dataset", "")
        if dataset == "nhts_filtered":
            print(f"Running experiment: {name} with dataset: {dataset}")
            run_experiment(name, exp)

if __name__ == "__main__":
    main()
