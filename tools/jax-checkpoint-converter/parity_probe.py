"""Probe paritas model untuk fixture JAX/Flax (TASK_40 Definition of Done).

Menghitung probe forward kecil (Dense lalu LayerNorm semantik Flax,
lalu proyeksi q) langsung dari params pytree Orbax sumber dengan
akumulasi float64 (NumPy), mencetak hasilnya sebagai JSON. Test Go
menghitung probe yang sama dari artefak SafeTensors hasil konversi.
Probe ini adalah komputasi fixture yang didefinisikan eksak, bukan
klaim paritas arsitektur model penuh.

Penggunaan:
    .venv/Scripts/python parity_probe.py src/interop/testdata/jax-checkpoint/checkpoint
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import orbax.checkpoint as ocp


def main() -> int:
    source = Path(sys.argv[1]).resolve()
    tree = ocp.StandardCheckpointer().restore(source)
    params = tree["params"]

    def f64(value) -> np.ndarray:
        return np.asarray(value, dtype=np.float64)

    kernel = f64(params["dense"]["kernel"])
    bias = f64(params["dense"]["bias"])
    scale = f64(params["norm"]["scale"])
    norm_bias = f64(params["norm"]["bias"])
    q_proj = f64(params["q_proj"]["kernel"])

    x = np.array([1.0, 0.5, -1.0, 2.0], dtype=np.float64)
    dense = x @ kernel + bias
    mean = dense.mean()
    var = dense.var()
    normalized = (dense - mean) / np.sqrt(var + 1e-6) * scale + norm_bias
    q_out = normalized[:2] @ q_proj.T
    out = np.concatenate([normalized, q_out])
    print(json.dumps(out.tolist()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
