from __future__ import annotations

import argparse
import os
import time


class TrainOptions:
    """Argument parser for GCN_Training/Train.py.

    This repo snapshot did not include the original `options` package.
    We provide a minimal implementation covering the attributes referenced
    across Train.py/Parser.py/Encoder_Decoder.py.
    """

    def __init__(self) -> None:
        self.initialized = False

    def initialize(self, parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        # I/O
        parser.add_argument("--dataset", default="clevr", choices=["clevr", "clevr-humans"])
        parser.add_argument("--run_dir", default="runs/default")
        parser.add_argument("--run_identifier", default="run")
        parser.add_argument("--run_timestamp", default=None)

        parser.add_argument("--clevr_vocab_path", default="data/clevr_vocab.json")
        parser.add_argument("--human_vocab_path", default="data/clevr_humans_vocab.json")
        parser.add_argument("--clevr_train_h5_path", default="")
        parser.add_argument("--clevr_val_h5_path", default="")
        parser.add_argument("--clevr_train_question_filename", default="")

        parser.add_argument("--batch_size", type=int, default=64)
        parser.add_argument("--synthetic_num_samples", type=int, default=256)

        # Used only when falling back to synthetic data.
        parser.add_argument("--input_vocab_size", type=int, default=32)
        parser.add_argument("--output_vocab_size", type=int, default=32)
        parser.add_argument("--answer_vocab_size", type=int, default=5)

        # Training
        parser.add_argument("--reinforce", action="store_true")
        parser.add_argument("--reward_decay", type=float, default=0.9)
        parser.add_argument("--entropy_factor", type=float, default=0.0)
        parser.add_argument("--num_iters", type=int, default=1000)
        parser.add_argument("--learning_rate", type=float, default=1e-4)
        parser.add_argument("--num_workers", type=int, default=0)
        parser.add_argument("--display_every", type=int, default=50)
        parser.add_argument("--checkpoint_every", type=int, default=200)

        parser.add_argument("--visualize_training", action="store_true")
        parser.add_argument("--visualize_training_wandb", action="store_true")
        parser.add_argument("--wandb_proj_name", default="magic_vqa")

        # Model
        parser.add_argument("--hidden_size", type=int, default=256)
        parser.add_argument("--word_vec_dim", type=int, default=300)
        parser.add_argument("--n_layers", type=int, default=1)
        parser.add_argument("--bidirectional", action="store_true")
        parser.add_argument("--variable_lengths", action="store_true")
        parser.add_argument("--use_attention", action="store_true")
        parser.add_argument("--encoder_max_len", type=int, default=50)
        parser.add_argument("--decoder_max_len", type=int, default=50)
        parser.add_argument("--start_id", type=int, default=1)
        parser.add_argument("--end_id", type=int, default=2)
        parser.add_argument("--word2vec_path", default=None)
        parser.add_argument("--fix_embedding", action="store_true")
        parser.add_argument("--gnn", action="store_true")
        parser.add_argument("--gembd_vec_dim", type=int, default=96)
        parser.add_argument("--is_padding_pos", action="store_true")

        # Runtime
        parser.add_argument("--gpu_ids", default="", help="e.g. '0' or '0,1' or empty for cpu")
        parser.add_argument("--load_checkpoint_path", default=None)
        parser.add_argument("--is_baseline_model", action="store_true")

        # Executor
        parser.add_argument("--executor", default="dummy", choices=["dummy", "clevr"])
        parser.add_argument("--clevr_scenes_json", default="")

        self.initialized = True
        return parser

    def parse(self, args=None):  # noqa: ANN001
        if not self.initialized:
            parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
            parser = self.initialize(parser)
        else:
            parser = self.parser  # type: ignore[attr-defined]

        opt = parser.parse_args(args=args)

        # Normalize gpu_ids to List[int]
        gpu_ids = []
        if isinstance(opt.gpu_ids, str) and opt.gpu_ids.strip():
            gpu_ids = [int(x) for x in opt.gpu_ids.split(",") if x.strip().isdigit()]
        opt.gpu_ids = gpu_ids

        # Timestamp + create run_dir
        if opt.run_timestamp is None:
            opt.run_timestamp = time.strftime("%Y%m%d_%H%M%S")
        opt.run_dir = os.path.join(opt.run_dir, f"{opt.run_identifier}_{opt.run_timestamp}")
        os.makedirs(opt.run_dir, exist_ok=True)

        return opt
