"""PyTorch MLP classifier and GRML v1 binary exporter."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainer.features import (
    HIDDEN1,
    HIDDEN2,
    LAYER_NORM_EPS,
    NUM_BUCKETS,
    fnv1a_64,
)

GRW_MAGIC = b"GRML"
GRW_VERSION = 1
HEADER_STRUCT = struct.Struct("<4sIIIIQ")  # 28 bytes


class GuardrailMLP(nn.Module):
    """Compact multilingual prompt-injection classifier exported to pure Rust."""

    def __init__(
        self,
        input_dim: int = NUM_BUCKETS,
        hidden1: int = HIDDEN1,
        hidden2: int = HIDDEN2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.ln1 = nn.LayerNorm(hidden1, eps=LAYER_NORM_EPS)
        self.drop1 = nn.Dropout(0.25)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.drop2 = nn.Dropout(0.15)
        self.fc3 = nn.Linear(hidden2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = self.ln1(h)
        h = F.gelu(h, approximate="tanh")
        h = self.drop1(h)
        h = self.fc2(h)
        h = F.gelu(h, approximate="tanh")
        h = self.drop2(h)
        return self.fc3(h).squeeze(-1)


def export_grw(model: GuardrailMLP, path: Path) -> int:
    """Exports trained weights to little-endian GRML v1 format with FNV-1a checksum."""
    model.eval()
    with torch.no_grad():
        arrays = [
            model.fc1.weight.detach().T.contiguous().cpu().to(torch.float32),
            model.fc1.bias.detach().contiguous().cpu().to(torch.float32),
            model.ln1.weight.detach().contiguous().cpu().to(torch.float32),
            model.ln1.bias.detach().contiguous().cpu().to(torch.float32),
            model.fc2.weight.detach().contiguous().cpu().to(torch.float32),
            model.fc2.bias.detach().contiguous().cpu().to(torch.float32),
            model.fc3.weight.detach().view(-1).contiguous().cpu().to(torch.float32),
            model.fc3.bias.detach().view(-1).contiguous().cpu().to(torch.float32),
        ]

    payload = bytearray()
    for tensor in arrays:
        flat = tensor.reshape(-1).tolist()
        payload.extend(struct.pack(f"<{len(flat)}f", *flat))

    payload_bytes = bytes(payload)
    checksum = fnv1a_64(payload_bytes)
    header = HEADER_STRUCT.pack(
        GRW_MAGIC,
        GRW_VERSION,
        model.input_dim,
        model.hidden1,
        model.hidden2,
        checksum,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    blob = header + payload_bytes
    path.write_bytes(blob)
    return len(blob)


def load_grw_header_and_verify(path: Path) -> Tuple[int, int, int, int, int]:
    """Reads GRML v1 header and verifies payload size and FNV-1a checksum."""
    data = path.read_bytes()
    if len(data) < HEADER_STRUCT.size:
        raise ValueError("GRW file shorter than header")
    magic, version, input_dim, hidden1, hidden2, checksum = HEADER_STRUCT.unpack_from(data, 0)
    if magic != GRW_MAGIC:
        raise ValueError(f"unexpected magic: {magic!r}")
    if version != GRW_VERSION:
        raise ValueError(f"unsupported version: {version}")

    expected_floats = (
        input_dim * hidden1
        + hidden1
        + hidden1
        + hidden1
        + hidden2 * hidden1
        + hidden2
        + hidden2
        + 1
    )
    payload = data[HEADER_STRUCT.size:]
    if len(payload) != expected_floats * 4:
        raise ValueError(f"payload size mismatch: got {len(payload)}, expected {expected_floats * 4}")
    if fnv1a_64(payload) != checksum:
        raise ValueError("GRW payload checksum mismatch")
    return version, input_dim, hidden1, hidden2, len(data)
