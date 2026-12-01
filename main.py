"""Run the DCASE2024 Task 2 pipeline: data preparation, training and visualisation.

Examples:
    python main.py                                     # all stages
    python main.py --stage data                        # download, crop and balance the data
    python main.py --stage train --loss-type arcface   # train and save a checkpoint
    python main.py --stage visualize --pretrained-file <checkpoint>.pth --method tsne

Training logs to Neptune. Set ``NEPTUNE_API_TOKEN`` or use
``--neptune-mode offline`` / ``--neptune-mode debug`` to run without an account.
"""

import argparse
from timeit import default_timer

from data.preprocessing import DataPreprocessing
from models.train import AnomalyDetection
from models.visualize_embedding import VisualizeEmbedding

STAGES = ["all", "data", "train", "visualize"]


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Show default values in the help, except ``None`` and flags."""

    def _get_help_string(self, action):
        if action.default is None or isinstance(action.default, bool):
            return action.help
        return super()._get_help_string(action)


def parse_args():
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(
        description="DCASE2024 Task 2 anomalous sound detection with BEATs.",
        formatter_class=HelpFormatter,
    )
    parser.add_argument("--stage", choices=STAGES, default="all", help="pipeline stage to run")
    parser.add_argument("--data-name", default="develop", help="dataset folder name")
    parser.add_argument("--data-root", help="directory holding the dataset folder (default: data/)")
    parser.add_argument(
        "--pretrained-dir",
        help="directory for BEATs and trained checkpoints (default: models/pretrained_models/)",
    )
    parser.add_argument("--seed", type=int, default=1998, help="random seed")

    train = parser.add_argument_group("training")
    train.add_argument("--k-smote", type=int, default=5, help="SMOTE neighbours")
    train.add_argument("--batch-size", type=int, default=32, help="batch size")
    train.add_argument("--num-instances", type=int, default=320000, help="training samples drawn in total")
    train.add_argument("--loss-type", choices=["adacos", "arcface"], default="adacos", help="classification loss")
    train.add_argument("--learning-rate", type=float, default=1e-4, help="peak learning rate of AdamW")
    train.add_argument("--step-warmup", type=int, default=120, help="batches per warm-up cycle")
    train.add_argument("--step-accumulation", type=int, default=8, help="batches per optimizer step")
    train.add_argument("--k-neighbors", type=int, default=2, help="k-NN neighbours of the detector")
    train.add_argument("--emb-size", type=int, help="embedding size (default: pooled size)")
    train.add_argument("--margin", type=float, help="ArcFace margin (default: 0.5)")
    train.add_argument("--scale", type=float, help="ArcFace scale (default: 64)")
    train.add_argument("--eval-every", type=int, default=50, help="evaluate every N optimizer steps")
    train.add_argument("--neptune-project", default="DCASE2024/wav-test", help="Neptune project")
    train.add_argument(
        "--neptune-mode", choices=["async", "sync", "offline", "debug"], default="async", help="Neptune mode"
    )

    visualize = parser.add_argument_group("visualisation")
    visualize.add_argument(
        "--pretrained-file",
        help="checkpoint in --pretrained-dir (default: the one trained in this run)",
    )
    visualize.add_argument("--method", choices=["umap", "tsne"], default="umap", help="dimension reduction")
    visualize.add_argument("--type-data", choices=["train", "test", "smote"], default="train", help="data to plot")
    visualize.add_argument("--show", action="store_true", help="open the plot in the browser")

    args = parser.parse_args()
    if args.stage == "visualize" and args.pretrained_file is None:
        parser.error("--stage visualize requires --pretrained-file")
    return args


def prepare_data(args):
    """Download the data, cache the cropped clips, metadata tables and SMOTE data."""
    data = DataPreprocessing(data_name=args.data_name, seed=args.seed, data_root=args.data_root)
    train_data, _, test_data, _ = data.load_data_raw()
    data.label_unique()
    data.id_timeseries_analysis()
    smote_data, _ = data.smote(k_smote=args.k_smote)
    print(
        f"train {train_data.shape}, test {test_data.shape}, smote {smote_data.shape}, "
        f"{data.num_classes_attribute()} attribute classes"
    )


def train(args):
    """Train the model and return the checkpoint file name."""
    anomaly_detection = AnomalyDetection(
        data_name=args.data_name, seed=args.seed, data_root=args.data_root, pretrained_dir=args.pretrained_dir
    )
    return anomaly_detection.anomaly_detection(
        project=args.neptune_project,
        k_smote=args.k_smote,
        batch_size=args.batch_size,
        num_instances=args.num_instances,
        loss_type=args.loss_type,
        learning_rate=args.learning_rate,
        step_warmup=args.step_warmup,
        step_accumulation=args.step_accumulation,
        k_neighbors=args.k_neighbors,
        margin=args.margin,
        scale=args.scale,
        emb_size=args.emb_size,
        neptune_mode=args.neptune_mode,
        eval_every=args.eval_every,
    )


def visualize(args, pretrained_file):
    """Plot the 3-D embedding of a checkpoint."""
    visualize_embedding = VisualizeEmbedding(
        data_name=args.data_name, seed=args.seed, data_root=args.data_root, pretrained_dir=args.pretrained_dir
    )
    visualize_embedding.visualize(
        pretrained_file=pretrained_file, method=args.method, type_data=args.type_data, show=args.show
    )


def main():
    """Run the selected pipeline stages."""
    args = parse_args()
    start = default_timer()
    pretrained_file = args.pretrained_file

    if args.stage in ("all", "data"):
        prepare_data(args)
    if args.stage in ("all", "train"):
        pretrained_file = train(args)
    if args.stage in ("all", "visualize"):
        visualize(args, pretrained_file)

    print(f"done in {default_timer() - start:.1f} s")


if __name__ == "__main__":
    main()
