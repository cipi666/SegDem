"""Strict stage boundaries and atomic, weight-only model loading."""

import os
from pathlib import Path

import torch

from net.proxy import JD3NetProxy

FORMAT = "segdem-restormer-v1"


def read_run(path, stage):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT or data.get("stage") != stage:
        raise ValueError(f"Expected a {stage} checkpoint created by this release")
    return data


def save_run(path, model, optimizer, epoch, best):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            format=FORMAT,
            stage=model.stage,
            epoch=epoch,
            best=best,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
        ),
        tmp,
    )
    os.replace(tmp, path)


def transfer_decoder(model, checkpoint):
    if model.stage != "demosaic":
        raise ValueError("Only Stage 2 accepts a pretrained decoder")
    state = read_run(checkpoint, "pretrain")["model"]
    decoder = {k.removeprefix("decoder."): v for k, v in state.items() if k.startswith("decoder.")}
    model.decoder.load_state_dict(decoder, strict=True)


def load_inference(model, checkpoint):
    if model.stage != "inference":
        raise ValueError("Expected an inference model")
    state = read_run(checkpoint, "demosaic")["model"]
    model.load_state_dict(
        {k: v for k, v in state.items() if not k.startswith(("adapters.", "alignment."))},
        strict=True,
    )
    return model.eval()


def load_proxy(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload.get("model", payload))
    if any(k.startswith("unified_base.") for k in state):
        state = {
            k.removeprefix("unified_base."): v
            for k, v in state.items()
            if k.startswith("unified_base.")
        }
    proxy = JD3NetProxy()
    proxy.load_state_dict(state, strict=True)
    return proxy.eval().requires_grad_(False)


def load_embedding(path, stage):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("stage", stage) != stage:
        raise ValueError(f"Task embedding is for another stage, expected {stage}")
    vector = payload.get("instruction_embedding", payload.get("text_embeddings"))
    if not torch.is_tensor(vector) or vector.ndim != 2 or len(vector) != 1:
        raise ValueError("Expected exactly one task vector with shape [1, D]")
    return vector.float()
