from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import h5py
import networkx as nx
import numpy as np
import torch


def get_questions_and_parsed_scenes(
    input_questions_json: str, input_parsed_img_scenes_json: str
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    with open(input_questions_json, "r", encoding="utf-8") as f:
        qj = json.load(f)
    questions = qj.get("questions", qj)
    with open(input_parsed_img_scenes_json, "r", encoding="utf-8") as f:
        sj = json.load(f)
    scenes = sj.get("scenes", sj)
    return questions, scenes


def _pad_2d(seqs: List[List[int]], pad: int = 0) -> np.ndarray:
    if not seqs:
        return np.zeros((0, 0), dtype=np.int64)
    max_len = max(len(s) for s in seqs)
    out = np.full((len(seqs), max_len), pad, dtype=np.int64)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = np.asarray(s, dtype=np.int64)
    return out


def save_h5(
    output_h5_path: str,
    vocab: Dict[str, Any],
    questions_encoded: List[List[int]],
    image_idxs: List[int],
    orig_idxs: List[int],
    programs_encoded: List[List[int]] | None = None,
    question_families: List[int] | None = None,
    answers: List[int] | None = None,
) -> None:
    os.makedirs(os.path.dirname(output_h5_path) or ".", exist_ok=True)

    with h5py.File(output_h5_path, "w") as f:
        f.create_dataset("questions", data=_pad_2d(questions_encoded, pad=0))
        f.create_dataset("image_idxs", data=np.asarray(image_idxs, dtype=np.int64))
        f.create_dataset("orig_idxs", data=np.asarray(orig_idxs, dtype=np.int64))
        if programs_encoded is not None and len(programs_encoded) > 0:
            f.create_dataset("programs", data=_pad_2d(programs_encoded, pad=0))
        if answers is not None and len(answers) > 0:
            f.create_dataset("answers", data=np.asarray(answers, dtype=np.int64))
        if question_families is not None and len(question_families) > 0:
            f.create_dataset("question_families", data=np.asarray(question_families, dtype=np.int64))

        f.attrs["vocab_json"] = json.dumps(vocab)


def save_graph_pairdata(
    output_prefix_path: str,
    data_s_list: List[Any],
    data_t_list: List[Any],
    is_directed_graph: bool = True,
) -> None:
    """Persist graph-related artifacts alongside the .h5.

    The original upstream code expects several files loaded by
    `GCN_Training.utils.load_mgn_graph_data`. This repo snapshot doesn't keep
    all intermediate networkx graphs, so we save lightweight placeholders to
    keep the pipeline unblocked, and we also store the torch_geometric lists.
    """

    n = min(len(data_s_list), len(data_t_list))

    # 1) Save torch_geometric Data lists for dataloader usage.
    torch.save(
        {"data_s_list": data_s_list[:n], "data_t_list": data_t_list[:n]},
        f"{output_prefix_path}_pairdata.pt",
    )

    # 2) Placeholders expected by load_mgn_graph_data
    empty_graphs = [nx.DiGraph() if is_directed_graph else nx.Graph() for _ in range(n)]
    for name in ["Gss", "Gts", "Gus", "Gus_matched"]:
        nx.write_gpickle(empty_graphs, f"{output_prefix_path}_{name}.gpickle")

    np.savez(
        f"{output_prefix_path}_G_embds.npz",
        Gs_embds=np.zeros((n, 1), dtype=np.float32),
        Gt_embds=np.zeros((n, 1), dtype=np.float32),
        Gts_pos=np.zeros((n, 1), dtype=np.float32),
    )

    torch.save(
        {"Ess": [None] * n, "Ets": [None] * n, "Eus_matched": [None] * n},
        f"{output_prefix_path}_edges.pt",
    )
