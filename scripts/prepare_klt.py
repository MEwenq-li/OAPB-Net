import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from oapb_net.data import (
    DEFAULT_TEST_DATASETS,
    DEFAULT_TRAIN_DATASETS,
    build_preprocess_for_dataset,
    discover_klt_datasets,
    dump_json,
    ensure_dir,
    split_metas_by_role,
    write_preprocess_bundle,
    write_rows,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Build OAPB-Net preprocess bundles from the KLT dataset.")
    parser.add_argument(
        "--dataset-root",
        default=os.path.join(PROJECT_ROOT, "KLTDataset"),
        help="Path to KLTDataset (default: OAPB-Net/KLTDataset)",
    )
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    return parser.parse_args()


def build_split(output_dir, split_name, metas):
    sols = []
    summaries = []
    for meta in metas:
        dataset_sols, summary = build_preprocess_for_dataset(meta)
        sols.extend(dataset_sols)
        summaries.append(summary)
        print(f'{meta["dataset"]}: kept {summary["kept_epochs"]}, skipped {summary["skipped_epochs"]}')
    write_preprocess_bundle(output_dir, split_name, sols, summaries)
    print(f"{split_name}: saved {len(sols)} epochs to {os.path.join(output_dir, 'preprocess.pkl')}")


def main():
    args = parse_args()
    ensure_dir(args.output_root)
    metas = discover_klt_datasets(args.dataset_root, DEFAULT_TRAIN_DATASETS, DEFAULT_TEST_DATASETS)
    train_metas, test_metas = split_metas_by_role(metas)
    meta_dir = os.path.join(args.output_root, "metadata")
    ensure_dir(meta_dir)
    write_rows(os.path.join(meta_dir, "datasets.csv"), metas)
    dump_json(os.path.join(meta_dir, "datasets.json"), metas)
    if args.split in ("train", "all"):
        build_split(os.path.join(args.output_root, "preprocess_train"), "train", train_metas)
    if args.split in ("test", "all"):
        build_split(os.path.join(args.output_root, "preprocess_test"), "test", test_metas)


if __name__ == "__main__":
    main()
