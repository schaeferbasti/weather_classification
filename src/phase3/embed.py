"""Frozen embeddings of every hour's window by the time-series foundation models MOMENT and Mantis (GPU step).

Both models stay frozen (no fine-tuning: far too few events). For every event, every hour's window of the P2
predictors (``windows.py``) is turned into one vector, once; the classifier on top (``ts_models.EmbeddingSVM``) is
then trained in every resampled draw like any other model. The embedding uses no labels, so no information from
the test blocks' events can leak into it.

Each channel (predictor) is embedded on its own as a univariate series and the channel embeddings are
concatenated (both models are channel-independent encoders). Before embedding, every channel is standardised with
its mean / std over all hours of the record: this uses predictor values only, never labels.

| Model  | Checkpoint (Hugging Face)   | Licence    | Input                                    | Per channel |
|--------|-----------------------------|------------|------------------------------------------|-------------|
| moment | ``AutonLab/MOMENT-1-large`` | MIT        | 512 steps: window left-padded, ``input_mask`` = 0 on padding | 1024 values |
| mantis | ``paris-noah/Mantis-8M``    | Apache-2.0 | 512 steps: window linearly interpolated (as the model card advises) | 256 values  |

Output: ``<run>/embeddings/<model>_<event>.npy`` (float32, one row per dataset row) and a ``.json`` with the meta
data. The package APIs (``momentfm``, ``mantis-tsfm``) are used as in their READMEs; check them in the smoke test.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase3.settings import WINDOW_HOURS, predictor_set
from src.phase3.windows import make_windows

EMBED_MODELS = ("moment", "mantis")
CHECKPOINT = {"moment": "AutonLab/MOMENT-1-large", "mantis": "paris-noah/Mantis-8M"}
SEQ_LEN = 512
BATCH = 512  # univariate series per forward pass


def embedding_path(out_dir: Path, model: str, event: str) -> Path:
    return Path(out_dir) / "embeddings" / f"{model}_{event}.npy"


def load_embeddings(out_dir: Path, model: str, event: str) -> np.ndarray:
    path = embedding_path(out_dir, model, event)
    if not path.exists():
        raise SystemExit(f"{path} missing: run the embed stage first (python -m src.phase3.run submit --stage embed)")
    return np.load(path, mmap_mode="r")


def _standardise(windows: np.ndarray) -> np.ndarray:
    mean = windows.mean(axis=(0, 2), keepdims=True)
    std = windows.std(axis=(0, 2), keepdims=True)
    return ((windows - mean) / np.where(std == 0, 1.0, std)).astype(np.float32)


def _moment(series: np.ndarray, device: str) -> np.ndarray:
    """series (m, length) -> (m, 1024)."""
    import torch
    from momentfm import MOMENTPipeline

    model = MOMENTPipeline.from_pretrained(CHECKPOINT["moment"], model_kwargs={"task_name": "embedding"})
    model.init()
    model.to(device).eval()
    m, length = series.shape
    out = []
    with torch.no_grad():
        for start in range(0, m, BATCH):
            chunk = series[start:start + BATCH]
            x = np.zeros((len(chunk), 1, SEQ_LEN), dtype=np.float32)
            x[:, 0, SEQ_LEN - length:] = chunk  # left padding: the window ends at the last step
            mask = np.zeros((len(chunk), SEQ_LEN), dtype=np.float32)
            mask[:, SEQ_LEN - length:] = 1.0
            result = model(x_enc=torch.from_numpy(x).to(device), input_mask=torch.from_numpy(mask).to(device))
            out.append(result.embeddings.float().cpu().numpy())
    return np.concatenate(out)


def _mantis(series: np.ndarray, device: str) -> np.ndarray:
    """series (m, length) -> (m, 256)."""
    import torch
    import torch.nn.functional as F
    from mantis.architecture import Mantis8M
    from mantis.trainer import MantisTrainer

    network = Mantis8M(device=device).from_pretrained(CHECKPOINT["mantis"])
    trainer = MantisTrainer(device=device, network=network)
    x = torch.from_numpy(series[:, None, :])
    x = F.interpolate(x, size=SEQ_LEN, mode="linear", align_corners=False).numpy()  # (m, 1, 512)
    out = [np.asarray(trainer.transform(x[start:start + BATCH]), dtype=np.float32) for start in range(0, len(x), BATCH)]
    return np.concatenate(out)


def run_embedding(df: pd.DataFrame, model: str, event: str, out_dir: Path, overwrite: bool = False) -> Path:
    import torch

    path = embedding_path(out_dir, model, event)
    if path.exists() and not overwrite:
        print(f"exists: {path}")
        return path
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    features = predictor_set("p2", event)
    windows = _standardise(make_windows(df, features, WINDOW_HOURS))  # (n, c, hours)
    n, c, hours = windows.shape
    series = windows.reshape(n * c, hours)  # row-major: all channels of hour 0, then hour 1, ...
    vectors = {"moment": _moment, "mantis": _mantis}[model](series, device)
    embedding = vectors.reshape(n, c * vectors.shape[1]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, embedding)
    meta = {"model": model, "checkpoint": CHECKPOINT[model], "event": event, "features": features,
            "window_hours": hours, "shape": list(embedding.shape), "device": device,
            "seconds": round(time.time() - t0, 1)}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    tmp.replace(path)  # written last and atomically: marks the embedding as done
    print(f"  {model} {event}: {embedding.shape} in {meta['seconds']} s on {device}", flush=True)
    return path
