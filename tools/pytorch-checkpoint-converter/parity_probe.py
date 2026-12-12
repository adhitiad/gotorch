"""Probe paritas model untuk fixture PyTorch (TASK_40 Definition of Done).

Menghitung probe forward kecil langsung dari checkpoint sumber dengan
PyTorch (akumulasi float64) dan mencetak hasilnya sebagai JSON. Test Go
menghitung probe yang sama dari artefak SafeTensors hasil konversi dan
membandingkan keduanya. Probe ini adalah komputasi fixture yang
didefinisikan eksak, bukan klaim paritas arsitektur model penuh.

Penggunaan:
    .venv/Scripts/python parity_probe.py src/interop/testdata/pytorch-checkpoint/state_dict.pt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch


def main() -> int:
    source = Path(sys.argv[1])
    state = torch.load(source, map_location="cpu", weights_only=True)
    emb = state["model.embed_tokens.weight"].to(torch.float64).numpy()
    lm_head = state["model.lm_head.weight"].to(torch.float64).numpy()
    norm = state["model.norm.weight"].to(torch.float64).numpy()
    q_proj = state["model.layers.0.self_attn.q_proj.weight"].to(torch.float64).numpy()

    ids = [0, 2]
    hidden = emb[ids] * norm
    projected = hidden @ q_proj.T
    logits = projected @ lm_head.T
    print(json.dumps(logits.reshape(-1).tolist()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
