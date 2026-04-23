import argparse
import os
import pickle
import sys

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from oapb_net.data import build_oapb_features_np, write_rows
from oapb_net.geometry import evaluate_solution, summarize_position
from oapb_net.model import OAPBNet


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate OAPB-Net.")
    parser.add_argument("--test-pkl", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="outputs/oapb_net_eval")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--method-name", default="oapb_net")
    return parser.parse_args()


def load_model(checkpoint_path: str, device: str):
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = OAPBNet(
        torch.tensor(payload["input_mean"], dtype=torch.float64),
        torch.tensor(payload["input_std"], dtype=torch.float64),
    ).double().to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def main():
    args = parse_args()
    device = args.device
    with open(args.test_pkl, "rb") as f:
        sols = pickle.load(f)
    model = load_model(args.checkpoint, device)

    pos_rows = []
    sat_rows = []
    weight_rows = []
    with torch.no_grad():
        for sol in sols:
            x = torch.tensor(build_oapb_features_np(sol), dtype=torch.float64, device=device)
            weight, bias, var = model(x)
            out = evaluate_solution(sol, args.method_name, weight, bias, device)
            if out is None:
                continue
            pos_rows.append(
                {
                    "method": args.method_name,
                    "dataset": sol["meta"]["dataset"],
                    "group": sol["meta"]["group"],
                    "role": sol["meta"]["role"],
                    "epoch_index": int(sol["meta"]["epoch_index"]),
                    "timestamp": float(sol["meta"]["timestamp"]),
                    "err_2d_m": out["err_2d_m"],
                    "err_3d_m": out["err_3d_m"],
                }
            )
            sat_rows.extend(out["per_sat_rows"])
            var_np = var.detach().cpu().numpy().reshape(-1)
            for row, var_i in zip(out["per_sat_rows"], var_np):
                weight_rows.append(
                    {
                        "method": row["method"],
                        "dataset": row["dataset"],
                        "epoch_index": row["epoch_index"],
                        "sat_name": row["sat_name"],
                        "system": row["system"],
                        "occlusion_state": row["occlusion_state"],
                        "weight": row["weight"],
                        "bias": row["bias"],
                        "variance_pred": float(var_i),
                    }
                )

    os.makedirs(args.output_dir, exist_ok=True)
    write_rows(os.path.join(args.output_dir, "pos_errs.csv"), pos_rows)
    write_rows(os.path.join(args.output_dir, "per_satellite_residuals.csv"), sat_rows)
    write_rows(os.path.join(args.output_dir, "weight_bias_outputs.csv"), weight_rows)
    write_rows(os.path.join(args.output_dir, "position_summary.csv"), [summarize_position(pos_rows)])
    print(f"saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
