# SPDX-License-Identifier: Apache-2.0
"""Off-road (TartanDrive) SFT dataset for Alpamayo 1.5.

Mirrors alpamayo_r1.data.pai.PAIDataset, but loads samples from our TartanDrive
adapter (`load_tartandrive_for_alpamayo`) instead of `load_physical_aiavdataset`.
Each example is a (clip_id, t0_us) pair; the sample dict is identical in shape, so
the same vla_preprocess (qwen processor) + collate work unchanged. Trajectory-only:
supervision target is the GT future trajectory (ego_future_xyz/rot).
"""
from __future__ import annotations

import json
import sys
from typing import Any

from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import Dataset

# td2_loader lives in the coc-autolabeler scripts directory
_COC_SCRIPTS = "/raid/home/ruchaa/projects/alpamayo-coc-autolabeler/scripts"
if _COC_SCRIPTS not in sys.path:
    sys.path.insert(0, _COC_SCRIPTS)
from td2_loader import load_td2_for_alpamayo  # noqa: E402


class TartanDriveDataset(Dataset):
    """SFT dataset over (clip_id, t0_us) examples from TartanDrive 2.0 KITTI data.

    Reads directly from data/tartandrive/<clip_id>/gps_odom + image_left_color —
    no pre-conversion to PAI format required.
    """

    def __init__(
        self,
        examples_path: str,
        runs_root: str,
        model_config: Any | None = None,
        vla_preprocess_args: dict | None = None,
        **_ignored: Any,
    ):
        with open(examples_path) as f:
            self.examples = [(e["clip_id"], int(e["t0_us"])) for e in json.load(f)]
        self.runs_root = runs_root

        self.vla_preprocess_func = None
        if model_config is not None and isinstance(model_config, dict):
            model_config = OmegaConf.create(model_config)
        if vla_preprocess_args is not None:
            self.vla_preprocess_func = instantiate(vla_preprocess_args, model_config=model_config)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        # On a degenerate/corrupted sample, fall through to the next valid example.
        # (never return None — the collate_fn can't handle it).
        n = len(self.examples)
        for off in range(n):
            clip_id, t0_us = self.examples[(idx + off) % n]
            try:
                sample_data = load_td2_for_alpamayo(clip_id, t0_us, self.runs_root)
            except Exception as e:
                if off == 0:
                    print(f"[TartanDriveDataset] skip {clip_id}@{t0_us}: {e!r}")
                continue
            for key in list(sample_data.keys()):  # squeeze ego (1,1,T,..)->(1,T,..)
                if key.startswith("ego_"):
                    sample_data[key] = sample_data[key].squeeze(0)
            if self.vla_preprocess_func is not None:
                sample_data["tokenized_data"] = self.vla_preprocess_func(data=sample_data)
            return sample_data
        raise RuntimeError("TartanDriveDataset: no loadable examples")
