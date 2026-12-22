"""Checkpointing with content hashes (reproducibility bookkeeping)."""
from __future__ import annotations

import hashlib
import io
import json
import os

import torch


def save_policy(path, policy, meta: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sd = {k: v.cpu() for k, v in policy.state_dict().items()}
    buf = io.BytesIO()
    torch.save(sd, buf)
    h = hashlib.sha256(buf.getvalue()).hexdigest()[:16]
    meta = dict(meta)
    meta["sha256_16"] = h
    torch.save({"state_dict": sd, "meta": meta}, path)
    with open(path + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    return h


def load_policy(path, builder):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    pol = builder(ck["meta"])
    pol.load_state_dict(ck["state_dict"])
    pol.eval()
    return pol, ck["meta"]
