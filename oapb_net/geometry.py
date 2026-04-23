import math
from typing import Dict

import numpy as np
import pymap3d as p3d
import tasgnss as tas
import torch

from .data import gt_to_antenna_ecef, squeeze_residual


CLIGHT = 299792458.0


def prepare_cache_for_sol(sol: Dict) -> None:
    gnss = sol["gnss"]
    tas.cache_data[id(sol)] = [
        gnss["pos"],
        gnss["cb"],
        None,
        None,
        gnss["data"],
        gnss["solve_data"],
        gnss["raw_data"],
    ]


def weighted_clock_bias(delta_m, var):
    delta_m = np.asarray(delta_m, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    safe_var = np.where(var > 0.0, var, 1.0)
    weights = 1.0 / safe_var
    return float(np.sum(weights * delta_m) / np.sum(weights))


def compute_gt_postfit(sol: Dict) -> np.ndarray:
    data = sol["gnss"]["data"]
    gt = np.asarray(sol["gt"], dtype=np.float64)
    gt_ecef = gt_to_antenna_ecef(gt)
    gt_prefit = []
    systems = []
    variances = []
    for sat_row in data:
        satpos = np.asarray(sat_row[3], dtype=np.float64)[:3]
        sdt = np.asarray(sat_row[4], dtype=np.float64)[0]
        corrected_pr = float(sat_row[5])
        sagnac = float(sat_row[6])
        iono = float(sat_row[7])
        tropo = float(sat_row[8])
        variance = float(sat_row[10])
        system = str(sat_row[2])
        geom = float(np.linalg.norm(satpos - gt_ecef))
        modeled_no_clock = geom + sagnac - CLIGHT * sdt + iono + tropo
        gt_prefit.append(corrected_pr - modeled_no_clock)
        variances.append(variance)
        systems.append(system)
    gt_prefit = np.asarray(gt_prefit, dtype=np.float64)
    variances = np.asarray(variances, dtype=np.float64)
    clock_by_sys = {}
    for system in sorted(set(systems)):
        mask = np.array([s == system for s in systems], dtype=bool)
        clock_by_sys[system] = weighted_clock_bias(gt_prefit[mask], variances[mask])
    return np.array([gt_prefit[i] - clock_by_sys[systems[i]] for i in range(len(systems))], dtype=np.float64)


def compute_pos_error(sol: Dict, pos) -> Dict[str, float]:
    pos_np = np.asarray(pos, dtype=np.float64).reshape(-1)
    gt = np.asarray(sol["gt"], dtype=np.float64)
    enu = np.array(
        p3d.ecef2enu(float(pos_np[0]), float(pos_np[1]), float(pos_np[2]), float(gt[1]), float(gt[2]), float(gt[3])),
        dtype=np.float64,
    ).reshape(-1)
    if len(gt) >= 10:
        enu = enu + np.asarray(gt[7:10], dtype=np.float64)
    return {
        "err_2d_m": float(np.linalg.norm(enu[:2])),
        "err_3d_m": float(np.linalg.norm(enu[:3])),
    }


def run_wls(sol: Dict, weights: torch.Tensor, bias: torch.Tensor, device: str, return_residual: bool = True):
    prepare_cache_for_sol(sol)
    return tas.wls_pnt_pos(
        sol,
        None,
        use_cache=True,
        return_residual=return_residual,
        w=weights,
        b=bias,
        enable_torch=True,
        device=device,
    )


def evaluate_solution(sol: Dict, method_name: str, weights: torch.Tensor, bias: torch.Tensor, device: str):
    result = run_wls(sol, weights, bias, device=device, return_residual=True)
    if not result["status"]:
        return None
    residual = squeeze_residual(result["residual_info"]["residual"])
    gt_postfit = compute_gt_postfit(sol)
    pos_metrics = compute_pos_error(sol, result["pos"])
    data = sol["gnss"]["data"]
    states = np.asarray(sol["occlusion_state"], dtype=np.int64)
    weight_np = weights.detach().cpu().numpy().reshape(-1)
    bias_np = bias.detach().cpu().numpy().reshape(-1)
    sat_rows = []
    for idx, sat_row in enumerate(data):
        sat_rows.append(
            {
                "method": method_name,
                "dataset": sol["meta"]["dataset"],
                "group": sol["meta"]["group"],
                "role": sol["meta"]["role"],
                "epoch_index": int(sol["meta"]["epoch_index"]),
                "timestamp": float(sol["meta"]["timestamp"]),
                "sat_name": str(sat_row[1]),
                "system": str(sat_row[2]),
                "occlusion_state": int(states[idx]),
                "snr_dbhz": float(sat_row[9]),
                "az_rad": float(sat_row[11]),
                "el_rad": float(sat_row[12]),
                "weight": float(weight_np[idx]),
                "bias": float(bias_np[idx]),
                "residual_signed_m": float(residual[idx]),
                "gt_postfit_m": float(gt_postfit[idx]),
            }
        )
    return {
        "pos": np.asarray(result["pos"], dtype=np.float64).reshape(-1),
        "cb": np.asarray(result["cb"], dtype=np.float64).reshape(-1),
        "err_2d_m": pos_metrics["err_2d_m"],
        "err_3d_m": pos_metrics["err_3d_m"],
        "per_sat_rows": sat_rows,
    }


def summarize_position(pos_rows):
    values = np.asarray([float(row["err_3d_m"]) for row in pos_rows], dtype=np.float64)
    return {
        "count": int(values.size),
        "max_m": float(values.max()) if values.size else float("nan"),
        "mean_m": float(values.mean()) if values.size else float("nan"),
        "rmse_m": float(math.sqrt(np.mean(values**2))) if values.size else float("nan"),
    }

