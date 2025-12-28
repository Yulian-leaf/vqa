from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

try:
    # When running `python GCN_Training/Train.py`, the script dir is first on sys.path
    # so `utils` resolves to `GCN_Training/utils.py`.
    import utils as gutils  # type: ignore
except Exception:  # pragma: no cover
    from GCN_Training import utils as gutils  # type: ignore


try:
    from torch_geometric.data import Data as PyGData
    from torch_geometric.data import Batch
except Exception:  # pragma: no cover
    PyGData = object  # type: ignore
    Batch = None  # type: ignore


class ClevrData(PyGData):
    """Small extension point used in Dataset.py."""


@dataclass
class _H5Config:
    h5_path: str
    pairdata_pt: Optional[str]


class ClevrH5Dataset(Dataset):
    def __init__(self, cfg: _H5Config):
        super().__init__()
        self.questions, self.programs, self.answers, self.image_idxs, self.orig_idxs, _qf = gutils.load_data_from_h5(
            cfg.h5_path
        )
        self.has_programs = self.programs is not None
        self.has_answers = self.answers is not None

        self.data_s_list = None
        self.data_t_list = None
        if cfg.pairdata_pt and os.path.exists(cfg.pairdata_pt):
            payload = torch.load(cfg.pairdata_pt, map_location="cpu")
            self.data_s_list = payload.get("data_s_list")
            self.data_t_list = payload.get("data_t_list")

    def __len__(self) -> int:
        return self.questions.size(0)

    def __getitem__(self, idx: int):
        x = self.questions[idx]
        y = self.programs[idx] if self.has_programs else torch.zeros((1,), dtype=torch.long)
        ans = torch.tensor(self.answers[idx], dtype=torch.long) if self.has_answers else torch.tensor(-1)
        img_idx = torch.tensor(self.image_idxs[idx], dtype=torch.long)

        g_data = None
        if self.data_s_list is not None and self.data_t_list is not None and idx < len(self.data_s_list):
            g_data = (self.data_s_list[idx], self.data_t_list[idx])

        return x, y, ans, img_idx, g_data


def _collate(batch):  # noqa: ANN001
    xs, ys, ans, img_idx, g_data = zip(*batch)
    x = torch.stack(xs, dim=0)
    y = torch.stack(ys, dim=0)
    ans = torch.stack(ans, dim=0)
    img_idx = torch.stack(img_idx, dim=0)

    if Batch is not None and g_data[0] is not None:
        s_list, t_list = zip(*g_data)
        batch_s = Batch.from_data_list(list(s_list))
        batch_t = Batch.from_data_list(list(t_list))
        g_out: Any = (batch_s, batch_t)
    else:
        g_out = None
    return x, y, ans, img_idx, g_out


def get_dataloader(opt, split: str):  # noqa: ANN001
    """Create dataloader used by Train.py.

    Expects an .h5 file produced by preprocessing.
    """

    if split not in {"train", "val"}:
        raise ValueError(f"split must be 'train' or 'val', got {split}")

    h5_path = getattr(opt, "clevr_train_h5_path" if split == "train" else "clevr_val_h5_path", "")

    # If no data provided, fall back to a tiny synthetic dataset so the training script
    # can run as a smoke test in this repo snapshot.
    if not h5_path:
        # Try to align synthetic token ranges with the vocab file used by the model.
        try:
            vocab_path = getattr(opt, "clevr_vocab_path", "data/clevr_vocab.json")
            if getattr(opt, "dataset", "clevr") == "clevr-humans":
                vocab_path = getattr(opt, "human_vocab_path", vocab_path)
            vocab = gutils.load_vocab(vocab_path)
            input_vocab_size = len(vocab["question_token_to_idx"])
            output_vocab_size = len(vocab["program_token_to_idx"])
            answer_vocab_size = len(vocab.get("answer_token_to_idx", {})) or 5
        except Exception:
            input_vocab_size = getattr(opt, "input_vocab_size", 32)
            output_vocab_size = getattr(opt, "output_vocab_size", 32)
            answer_vocab_size = getattr(opt, "answer_vocab_size", 5)

        encoder_max_len = getattr(opt, "encoder_max_len", 20)
        decoder_max_len = getattr(opt, "decoder_max_len", 20)
        start_id = getattr(opt, "start_id", 1)
        end_id = getattr(opt, "end_id", 2)

        class _Synthetic(Dataset):
            def __init__(self, n: int):
                self.n = n

            def __len__(self):
                return self.n

            def __getitem__(self, idx: int):
                x = torch.randint(0, input_vocab_size, (encoder_max_len,), dtype=torch.long)
                x[-1] = end_id

                y = torch.randint(0, output_vocab_size, (decoder_max_len,), dtype=torch.long)
                y[0] = start_id
                y[-1] = end_id

                ans = torch.randint(0, answer_vocab_size, (1,), dtype=torch.long).squeeze(0)
                img_idx = torch.tensor(idx, dtype=torch.long)
                return x, y, ans, img_idx, None

        ds = _Synthetic(n=getattr(opt, "synthetic_num_samples", 256))
        return DataLoader(
            ds,
            batch_size=getattr(opt, "batch_size", 64),
            shuffle=(split == "train"),
            num_workers=getattr(opt, "num_workers", 0),
            collate_fn=_collate,
            drop_last=False,
        )

    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"H5 file not found: {h5_path}")

    prefix = os.path.splitext(h5_path)[0]
    pairdata_pt = f"{prefix}_pairdata.pt"
    cfg = _H5Config(h5_path=h5_path, pairdata_pt=pairdata_pt if os.path.exists(pairdata_pt) else None)
    ds = ClevrH5Dataset(cfg)

    return DataLoader(
        ds,
        batch_size=getattr(opt, "batch_size", 64),
        shuffle=(split == "train"),
        num_workers=getattr(opt, "num_workers", 0),
        collate_fn=_collate,
        drop_last=False,
    )
