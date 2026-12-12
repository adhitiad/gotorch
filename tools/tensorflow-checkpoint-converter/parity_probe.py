"""Probe paritas model untuk fixture TensorFlow (TASK_40 Definition of Done).

Menghitung probe forward kecil langsung dari checkpoint TF V2 sumber
dengan pembacaan data-only `tf.train.load_checkpoint` dan akumulasi
float64 (NumPy), mencetak hasilnya sebagai JSON. Test Go menghitung
probe yang sama dari artefak SafeTensors hasil konversi. Probe ini
adalah komputasi fixture yang didefinisikan eksak, bukan klaim paritas
arsitektur model penuh.

Penggunaan:
    .venv/Scripts/python parity_probe.py src/interop/testdata/tensorflow-checkpoint/model-1
"""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

SUFFIX = "/.ATTRIBUTES/VARIABLE_VALUE"


def main() -> int:
    prefix = sys.argv[1]
    reader = tf.train.load_checkpoint(prefix)

    def tensor(path: str) -> np.ndarray:
        return np.asarray(reader.get_tensor(path + SUFFIX), dtype=np.float64)

    emb = tensor("model/embed_tokens")
    lm_head = tensor("model/lm_head")
    norm = tensor("model/norm")
    q_proj = tensor("model/layers/0/q_proj")

    ids = [0, 1]
    hidden = emb[ids] * norm
    head = hidden @ lm_head.T
    q_out = hidden[:, :2] @ q_proj.T
    out = np.concatenate([head.reshape(-1), q_out.reshape(-1)])
    print(json.dumps(out.tolist()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
