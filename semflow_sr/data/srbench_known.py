"""Exact SRBench known-ground-truth task protocol used by DDSR."""
from __future__ import annotations

from pathlib import Path
import hashlib
from urllib.request import urlopen

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .benchmark_loader import SRTask


_PMLB_COMMIT = "7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68"
_MISSING_SHA256 = {
    "strogatz_bacres1": "f7d87339bd5bdb369062a4f658e4d9f6ee015ad7fa7b84c45a00412f10cb2199",
    "strogatz_bacres2": "c05520ed4bf8006852111ab68e7286b8bee59f4f9ab42735c4e81ea1bb86acca",
    "strogatz_barmag1": "5ebd813b1e30817354b31d0f51e4ad3a31dea6fa2f1eb85680112bea6ec63e9b",
    "strogatz_barmag2": "8035290734d43191c1667a085688cb2578c3a2e76e3fa21406b850dda80bc497",
    "strogatz_glider1": "7c4569a2a96861c3cd072b0914286c14a22057f81d1c2ff158a29e5dbc06e749",
    "strogatz_glider2": "9a3bd7573b3d0379ccf288c6284298a71f9a351d70b996ede69b5a97e883d94d",
    "strogatz_lv1": "3617c04bc9113a437fdf8650b14878935e7feafc0785d75da2227646e337756b",
    "strogatz_lv2": "610a94a55c4ffbd15e1c33063b48ee19f4e1501fe941358417e4add861f6b2c9",
    "strogatz_predprey1": "8d7f414e24783d53a20842e667b271a05930ec101a0f5202f04216c516bdb811",
    "strogatz_predprey2": "a8a1931c568c9637e3671aa4919cc6a1a3acfa26358fd3f81ca89e4b01f96a72",
    "strogatz_shearflow1": "a71c05581e59bc83a6e500c66ea94ff9e355d5e457f0b094e10a61e7f13fdecc",
    "strogatz_shearflow2": "1d1044351977e97152308049736d1414e38d8167b7499121cb44fcd562f41fc1",
    "strogatz_vdp1": "fe71082adec0b48fe905dfc0d34b92e1d5560ad5ed9da80f9f6edd3ab924ff88",
    "strogatz_vdp2": "789b632ebe707dd1acfbb9ab41641f028bb594677aa620ba76ef71662a514793",
}


def load_srbench_known_tasks(
    root: str | Path,
    *,
    seed: int,
    target_noise: float,
    missing_cache: str | Path = "data/cache/srbench_pmlb",
) -> list[SRTask]:
    tasks = list(iter_srbench_known_tasks(
        root, seed=seed, target_noise=target_noise, missing_cache=missing_cache,
    ))
    if len(tasks) != 133:
        raise RuntimeError(f"expected 133 SRBench known-GT tasks, found {len(tasks)}")
    return tasks


def iter_srbench_known_tasks(
    root: str | Path,
    *,
    seed: int,
    target_noise: float,
    missing_cache: str | Path = "data/cache/srbench_pmlb",
):
    """Yield one exact-protocol task at a time to bound evaluation memory."""
    root = Path(root)
    for dataset_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        metadata = yaml.safe_load((dataset_dir / "metadata.yaml").read_text())
        variables = [str(item["name"]) for item in metadata.get("features", [])]
        formula = _metadata_formula(metadata)
        files = list(dataset_dir.glob("*.tsv.gz"))
        if files:
            frame = pd.read_csv(files[0], sep="\t", compression="gzip")
            x = frame[variables].to_numpy(float)
            y = frame["target"].to_numpy(float)
        else:
            x, y = _fetch_missing(dataset_dir.name, Path(missing_cache))
            if int(x.shape[1]) != len(variables):
                raise ValueError(f"SRBench feature mismatch for {dataset_dir.name}")
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, train_size=0.75, test_size=0.25, random_state=int(seed),
        )
        x_scaler = StandardScaler().fit(x_train)
        y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
        x_train_scaled = x_scaler.transform(x_train)
        x_test_scaled = x_scaler.transform(x_test)
        y_train_scaled = y_scaler.transform(y_train.reshape(-1, 1)).reshape(-1)
        y_test_scaled = y_scaler.transform(y_test.reshape(-1, 1)).reshape(-1)
        if float(target_noise) > 0:
            rng = np.random.RandomState(int(seed))
            y_train_scaled = y_train_scaled + rng.normal(
                0.0,
                float(target_noise) * np.sqrt(np.mean(np.square(y_train_scaled))),
                size=len(y_train_scaled),
            )
        yield SRTask(
            dataset_dir.name,
            x_train_scaled,
            y_train_scaled,
            x_test_scaled,
            y_test_scaled,
            formula,
            variables,
            {
                "suite": "srbench_known",
                "target_noise": float(target_noise),
                "seed": int(seed),
                "x_mean": x_scaler.mean_.tolist(),
                "x_scale": x_scaler.scale_.tolist(),
                "y_mean": float(y_scaler.mean_[0]),
                "y_scale": float(y_scaler.scale_[0]),
                "source_path": str(files[0]) if files else "pmlb_fetch",
            },
        )


def _metadata_formula(metadata: dict) -> str:
    equations = [
        line.strip() for line in str(metadata.get("description", "")).splitlines()
        if "=" in line
    ]
    if not equations:
        raise ValueError(f"metadata has no symbolic equation: {metadata.get('dataset')}")
    return equations[0].split("=", 1)[1].strip()


def _fetch_missing(name: str, cache: Path) -> tuple[np.ndarray, np.ndarray]:
    cache.mkdir(parents=True, exist_ok=True)
    expected = _MISSING_SHA256.get(name)
    if expected is None:
        raise FileNotFoundError(f"no pinned SRBench asset for {name}")
    path = cache / f"{name}.tsv.gz"
    if not path.exists() or _sha256(path) != expected:
        url = (
            "https://media.githubusercontent.com/media/EpistasisLab/pmlb/"
            f"{_PMLB_COMMIT}/datasets/{name}/{name}.tsv.gz"
        )
        payload = urlopen(url, timeout=90).read()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise RuntimeError(f"SHA256 mismatch for {name}")
        path.write_bytes(payload)
    frame = pd.read_csv(path, sep="\t", compression="gzip")
    return frame.drop(columns=["target"]).to_numpy(float), frame["target"].to_numpy(float)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
