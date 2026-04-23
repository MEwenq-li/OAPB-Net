import argparse
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pymap3d as p3d
import torch
import torch.nn.functional as F
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from oapb_net.data import build_oapb_features_np, collect_feature_stats, dump_json, write_rows
from oapb_net.geometry import compute_gt_postfit, prepare_cache_for_sol, run_wls
from oapb_net.model import OAPBNet


def parse_args():
    parser = argparse.ArgumentParser(description="Train OAPB-Net.")
    parser.add_argument("--train-pkl", required=True)
    parser.add_argument("--output-dir", default="outputs/oapb_net")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--batch", type=int, default=1500)
    parser.add_argument("--lambda-bias", type=float, default=1.0)
    parser.add_argument("--lambda-nll", type=float, default=0.2)
    parser.add_argument("--lambda-pos", type=float, default=0.1)
    parser.add_argument("--loss-type", choices=["2d", "3d"], default="3d")
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    return parser.parse_args()


def build_feature_tensor(sol, device):
    return torch.tensor(build_oapb_features_np(sol), dtype=torch.float64, device=device)


def build_target_tensor(sol, device):
    if "gt_postfit_target" not in sol:
        sol["gt_postfit_target"] = np.maximum(compute_gt_postfit(sol), 0.0)
    return torch.tensor(np.asarray(sol["gt_postfit_target"], dtype=np.float64), dtype=torch.float64, device=device)


def save_payload(path, model, input_mean, input_std, args):
    torch.save(
        {
            "arch": "oapb_net",
            "state_dict": model.state_dict(),
            "input_mean": input_mean,
            "input_std": input_std,
            "loss_type": args.loss_type,
            "lambda_bias": args.lambda_bias,
            "lambda_nll": args.lambda_nll,
            "lambda_pos": args.lambda_pos,
        },
        path,
    )


def main():
    args = parse_args()
    device = args.device
    with open(args.train_pkl, "rb") as f:
        sols = pickle.load(f)

    input_mean, input_std = collect_feature_stats(sols)
    model = OAPBNet(
        torch.tensor(input_mean, dtype=torch.float64),
        torch.tensor(input_std, dtype=torch.float64),
    ).double().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_dims = 2 if args.loss_type == "2d" else 3

    timestamp = datetime.now().strftime("%Y-%m-%d_%H_%M")
    run_dir = os.path.join(args.output_dir, timestamp)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    dump_json(os.path.join(run_dir, "train_args.json"), vars(args))

    log_rows = []
    for epoch in range(args.epochs):
        total_loss = 0.0
        total_bias = 0.0
        total_pos = 0.0
        step = 0
        accum_loss = 0.0
        optimizer.zero_grad()
        order = torch.randperm(len(sols)).tolist()
        with tqdm(order, desc=f"OAPB Epoch {epoch + 1}") as t:
            for idx in t:
                sol = sols[idx]
                prepare_cache_for_sol(sol)
                x = build_feature_tensor(sol, device)
                target = build_target_tensor(sol, device)
                weight, bias, var = model(x)

                bias_loss = F.smooth_l1_loss(bias, target, reduction="mean")
                bias_err = bias - target
                nll_loss = 0.5 * torch.mean((bias_err**2) / var + torch.log(var))

                result = run_wls(sol, weight, bias, device=device, return_residual=False)
                pos_loss = torch.tensor(0.0, dtype=torch.float64, device=device)
                if result["status"]:
                    gt = sol["gt"]
                    pos = result["pos"]
                    enu = torch.hstack(p3d.ecef2enu(*pos[:3], gt[1], gt[2], gt[3])) + torch.tensor(
                        gt[7:10], dtype=torch.float64, device=device
                    )
                    pos_loss = torch.norm(enu[:loss_dims])
                    if pos_loss > 200:
                        pos_loss = torch.tensor(200.0, dtype=torch.float64, device=device)

                total = args.lambda_bias * bias_loss + args.lambda_nll * nll_loss + args.lambda_pos * pos_loss
                accum_loss = accum_loss + total
                total_loss += float(total.item())
                total_bias += float(bias_loss.item())
                total_pos += float(pos_loss.item())
                step += 1
                if step % args.batch == 0:
                    accum_loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    accum_loss = 0.0
                t.set_postfix({"loss": float(total.item()), "bias": float(bias_loss.item())})
        if isinstance(accum_loss, torch.Tensor) and accum_loss.requires_grad:
            accum_loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        avg_loss = total_loss / max(len(sols), 1)
        avg_bias = total_bias / max(len(sols), 1)
        avg_pos = total_pos / max(len(sols), 1)
        print(f"epoch {epoch + 1}: avg_loss={avg_loss:.6f} avg_bias={avg_bias:.6f} avg_pos={avg_pos:.6f}")
        log_rows.append({"epoch": epoch + 1, "avg_loss": avg_loss, "avg_bias": avg_bias, "avg_pos": avg_pos})
        if (epoch + 1) % args.checkpoint_interval == 0:
            save_payload(os.path.join(ckpt_dir, f"checkpoint_epoch_{epoch + 1}.pth"), model, input_mean, input_std, args)

    final_path = os.path.join(run_dir, "oapb_net_model.pth")
    save_payload(final_path, model, input_mean, input_std, args)
    write_rows(os.path.join(run_dir, "train_log.csv"), log_rows)
    print(f"saved final model to {final_path}")


if __name__ == "__main__":
    main()
