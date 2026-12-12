"""Probe paritas model untuk fixture paket MLX (TASK_40 Definition of Done).

Runtime MLX tidak dapat dimuat di host referensi Windows, sehingga
referensi dihitung dengan NumPy float64 langsung dari array paket
SafeTensors sumber — jalur data yang sama dengan yang dibaca converter
data-only, tetapi implementasi komputasi yang independen dari Go.
Test Go menghitung probe yang sama dari artefak SafeTensors hasil
konversi. Probe ini adalah komputasi fixture yang didefinisikan eksak,
bukan klaim paritas runtime MLX atau arsitektur model penuh.

Penggunaan:
    .venv/Scripts/python parity_probe.py src/interop/testdata/mlx-checkpoint/weights.safetensors
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def main() -> int:
    source = Path(sys.argv[1])
    arrays = load_file(str(source))

    def f64(name: str) -> np.ndarray:
        return np.asarray(arrays[name], dtype=np.float64)

    emb = f64("model.embed_tokens.weight")
    norm = f64("model.norm.weight")
    q_proj = f64("model.layers.0.self_attn.q_proj.weight")

    ids = [1, 3]
    hidden = emb[ids] * norm
    projected = hidden @ q_proj.T
    print(json.dumps(projected.reshape(-1).tolist()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
