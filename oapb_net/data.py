import copy
import csv
import json
import math
import os
import pickle
from glob import glob
from typing import Dict, List, Tuple

import numpy as np
import tasgnss as tas


SYS_MAP = {"G": 0, "R": 1, "E": 2, "C": 3, "J": 4}
SYSTEM_FILTER = ("G", "C")
OCCLUSION_KEEP = (0, 1, 2)
LEVER_ARM_Y_M = 0.86
LEVER_ARM_Z_M = -0.31

DEFAULT_TRAIN_DATASETS = (
    "0610_klt3_404",
    "1109_klt3_666",
    "1116_klt3_649",
)
DEFAULT_TEST_DATASETS = (
    "0610_klt1_203",
    "0610_klt2_209",
    "1109_klt1_421",
    "1109_klt2_294",
    "1109_klt2_301",
    "1116_klt1_184",
    "1116_klt2_169",
)

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def dump_json(path: str, payload) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_rows(path: str, rows: List[Dict], fieldnames=None) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def dataset_name_from_path(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def split_group_from_name(dataset_name: str) -> str:
    if "_klt1_" in dataset_name:
        return "klt1"
    if "_klt2_" in dataset_name:
        return "klt2"
    if "_klt3_" in dataset_name:
        return "klt3"
    return "unknown"


def role_from_name(dataset_name: str) -> str:
    group = split_group_from_name(dataset_name)
    if group == "klt3":
        return "train_klt3"
    if group == "klt1":
        return "test_klt1"
    if group == "klt2":
        return "test_klt2"
    return "unused"


def discover_klt_datasets(
    dataset_root: str,
    train_names: Tuple[str, ...] = DEFAULT_TRAIN_DATASETS,
    test_names: Tuple[str, ...] = DEFAULT_TEST_DATASETS,
) -> List[Dict]:
    metas = []
    config_root = os.path.join(dataset_root, "config")
    use_names = set(train_names) | set(test_names)
    for config_path in sorted(glob(os.path.join(config_root, "*.json"))):
        dataset_name = dataset_name_from_path(config_path)
        if dataset_name not in use_names:
            continue
        with open(config_path, "r", encoding="utf-8") as f:
            conf = json.load(f)
        dataset_upper = dataset_name.upper()
        label_root = os.path.join(dataset_root, "label", dataset_upper)
        metas.append(
            {
                "dataset": dataset_name,
                "dataset_upper": dataset_upper,
                "date_tag": dataset_name.split("_", 1)[0],
                "group": split_group_from_name(dataset_name),
                "role": role_from_name(dataset_name),
                "config_path": config_path,
                "obs_path": os.path.normpath(os.path.join(dataset_root, conf["files"][0])),
                "aux_path": os.path.normpath(os.path.join(dataset_root, conf["files"][1])),
                "gt_path": os.path.normpath(os.path.join(dataset_root, conf["gt"])),
                "gts_rot_path": os.path.normpath(os.path.join(dataset_root, conf["gt"].replace("gt.csv", "gts_rot.csv"))),
                "label_root": label_root,
                "label_dir": os.path.join(label_root, f"{dataset_upper}_label"),
                "nlos_path": os.path.join(label_root, "nlos.pkl"),
                "start_utc": float(conf["start_utc"]),
                "end_utc": float(conf["end_utc"]),
            }
        )
    return metas


def split_metas_by_role(metas: List[Dict]):
    train = [m for m in metas if m["role"] == "train_klt3"]
    test = [m for m in metas if m["role"].startswith("test_")]
    return train, test


def load_label_map(label_dir: str) -> Dict[int, Dict]:
    labels = {}
    json_files = sorted(f for f in os.listdir(label_dir) if f.endswith(".json"))
    for name in json_files:
        epoch_index = int(os.path.splitext(name)[0]) - 1
        path = os.path.join(label_dir, name)
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        labels[epoch_index] = {
            "json_name": name,
            "image_name": obj.get("image_name", ""),
            "sat_map": {item["sat_id"]: int(item["state"]) for item in obj.get("satellites", [])},
        }
    return labels


def validate_label_alignment(meta: Dict, labels: Dict[int, Dict], epoch_count: int) -> None:
    if os.path.exists(meta["nlos_path"]):
        with open(meta["nlos_path"], "rb") as f:
            nlos = pickle.load(f)
        if len(nlos) != len(labels):
            raise RuntimeError(f'{meta["dataset"]}: nlos length mismatch')
    if len(labels) != epoch_count:
        raise RuntimeError(f'{meta["dataset"]}: label count mismatch')


def _r(deg: float) -> float:
    return deg * math.pi / 180.0


def leverarm_correction(gt_row: np.ndarray) -> np.ndarray:
    roll, pitch, heading = gt_row[4:7]
    yaw = -heading
    c_phi = np.cos(_r(roll))
    s_phi = np.sin(_r(roll))
    c_theta = np.cos(_r(pitch))
    s_theta = np.sin(_r(pitch))
    c_psi = np.cos(_r(yaw))
    s_psi = np.sin(_r(yaw))
    t_body2enu = np.array(
        [
            [c_psi * c_phi - s_psi * s_theta * s_phi, -s_psi * c_theta, c_psi * s_phi + s_psi * s_theta * c_phi, 0.0],
            [s_psi * c_phi + c_psi * s_theta * s_phi, c_psi * c_theta, s_psi * s_phi - c_psi * s_theta * c_phi, 0.0],
            [-c_theta * s_phi, s_theta, c_theta * c_phi, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    arm_local_tmp = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, LEVER_ARM_Y_M],
            [0.0, 0.0, 1.0, LEVER_ARM_Z_M],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    arm_local = t_body2enu @ arm_local_tmp
    return np.hstack([gt_row, arm_local[:3, 3]])


def geodetic_to_ecef(lat_deg: float, lon_deg: float, h_m: float) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (n + h_m) * cos_lat * cos_lon
    y = (n + h_m) * cos_lat * sin_lon
    z = (n * (1.0 - WGS84_E2) + h_m) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def enu_to_ecef_delta(east_m: float, north_m: float, up_m: float, lat_deg: float, lon_deg: float) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)
    rot = np.array(
        [
            [-sin_lon, -sin_lat * cos_lon, cos_lat * cos_lon],
            [cos_lon, -sin_lat * sin_lon, cos_lat * sin_lon],
            [0.0, cos_lat, sin_lat],
        ],
        dtype=np.float64,
    )
    return rot @ np.array([east_m, north_m, up_m], dtype=np.float64)


def gt_to_antenna_ecef(gt: np.ndarray) -> np.ndarray:
    base = geodetic_to_ecef(float(gt[1]), float(gt[2]), float(gt[3]))
    if len(gt) >= 10:
        base += enu_to_ecef_delta(float(gt[7]), float(gt[8]), float(gt[9]), float(gt[1]), float(gt[2]))
    return base


def squeeze_residual(residual) -> np.ndarray:
    arr = np.asarray(residual, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    return arr.reshape(-1)


def filter_value_by_indices(value, keep_idx, total_len):
    if isinstance(value, np.ndarray):
        if value.ndim >= 1 and value.shape[0] == total_len:
            if value.ndim == 2 and value.shape[1] == total_len:
                return value[np.ix_(keep_idx, keep_idx)]
            return value[keep_idx].copy()
        return value.copy()
    if isinstance(value, list) and len(value) == total_len:
        return [copy.deepcopy(value[i]) for i in keep_idx]
    return copy.deepcopy(value)


def filter_solution_dict(ret: Dict, keep_idx: List[int]) -> Dict:
    total_len = len(ret["data"])
    keep_idx = np.asarray(keep_idx, dtype=np.int64)
    gnss = {
        "status": ret["status"],
        "pos": np.asarray(ret["pos"], dtype=np.float64).copy(),
        "cb": np.asarray(ret["cb"], dtype=np.float64).copy(),
        "msg": ret["msg"],
        "data": np.asarray(ret["data"], dtype=object)[keep_idx].copy(),
        "solve_data": {},
        "raw_data": [copy.deepcopy(ret["raw_data"][i]) for i in keep_idx],
        "residual_info": {},
    }
    for key, value in ret["solve_data"].items():
        gnss["solve_data"][key] = filter_value_by_indices(value, keep_idx, total_len)
    residual_info = ret.get("residual_info", {})
    if residual_info:
        residual = squeeze_residual(residual_info["residual"])[keep_idx]
        gnss["residual_info"]["residual"] = residual.reshape(-1, 1)
        if "H" in residual_info:
            gnss["residual_info"]["H"] = np.asarray(residual_info["H"], dtype=np.float64)[keep_idx].copy()
        if "W" in residual_info:
            w_arr = np.asarray(residual_info["W"], dtype=np.float64)
            gnss["residual_info"]["W"] = w_arr[np.ix_(keep_idx, keep_idx)].copy()
    return gnss


def build_preprocess_for_dataset(meta: Dict):
    labels = load_label_map(meta["label_dir"])
    gt_rows = np.loadtxt(meta["gts_rot_path"], delimiter=",")
    obs, nav, _sta = tas.read_obs(meta["obs_path"], meta["aux_path"])
    epochs = tas.filter_obs(tas.split_obs(obs), meta["start_utc"], meta["end_utc"])
    if len(epochs) != len(gt_rows):
        raise RuntimeError(f'{meta["dataset"]}: obs and gt length mismatch')
    validate_label_alignment(meta, labels, len(epochs))

    sols = []
    skipped = 0
    for epoch_index, (epoch_obs, gt_row) in enumerate(zip(epochs, gt_rows)):
        ret = tas.wls_pnt_pos(epoch_obs, nav, return_residual=True, w=1)
        if not ret["status"]:
            skipped += 1
            continue
        sat_names = [str(row[1]) for row in ret["data"]]
        systems = [str(row[2]) for row in ret["data"]]
        epoch_label = labels[epoch_index]
        states = np.array(
            [epoch_label["sat_map"].get(sat_name, 3) if system in SYSTEM_FILTER else 3 for sat_name, system in zip(sat_names, systems)],
            dtype=np.int64,
        )
        keep_idx = [
            idx
            for idx, (system, state) in enumerate(zip(systems, states))
            if system in SYSTEM_FILTER and int(state) in OCCLUSION_KEEP
        ]
        if len(keep_idx) < 5:
            skipped += 1
            continue
        gnss = filter_solution_dict(ret, keep_idx)
        filtered_systems = [str(row[2]) for row in gnss["data"]]
        if len(set(filtered_systems)) + 3 > len(filtered_systems):
            skipped += 1
            continue
        sols.append(
            {
                "gnss": gnss,
                "gt": leverarm_correction(gt_row),
                "meta": {
                    "dataset": meta["dataset"],
                    "role": meta["role"],
                    "group": meta["group"],
                    "date_tag": meta["date_tag"],
                    "epoch_index": epoch_index,
                    "timestamp": float(gt_row[0]),
                    "label_json": epoch_label["json_name"],
                    "label_image_name": epoch_label["image_name"],
                },
                "occlusion_state": states[np.asarray(keep_idx, dtype=np.int64)].copy(),
            }
        )
    return sols, {
        "dataset": meta["dataset"],
        "role": meta["role"],
        "kept_epochs": len(sols),
        "skipped_epochs": skipped,
    }


def write_preprocess_bundle(output_dir: str, split_name: str, sols: List[Dict], summaries: List[Dict]) -> None:
    ensure_dir(output_dir)
    with open(os.path.join(output_dir, "preprocess.pkl"), "wb") as f:
        pickle.dump(sols, f)
    write_rows(
        os.path.join(output_dir, "dataset_summary.csv"),
        summaries,
        fieldnames=["dataset", "role", "kept_epochs", "skipped_epochs"],
    )
    dump_json(os.path.join(output_dir, "bundle_info.json"), {"split": split_name, "num_epochs": len(sols), "datasets": summaries})


def one_hot_system(systems) -> np.ndarray:
    indices = np.array([SYS_MAP[str(system)] for system in systems], dtype=np.int64)
    return np.eye(len(SYS_MAP), dtype=np.float64)[indices]


def one_hot_occlusion(states) -> np.ndarray:
    mapping = {0: 0, 1: 1, 2: 2}
    indices = np.array([mapping[int(state)] for state in states], dtype=np.int64)
    return np.eye(3, dtype=np.float64)[indices]


def build_fc_features_np(sol: Dict) -> np.ndarray:
    data = sol["gnss"]["data"]
    residual = squeeze_residual(sol["gnss"]["residual_info"]["residual"])
    systems = np.asarray(data[:, 2], dtype=object)
    return np.hstack(
        [
            np.asarray(data[:, 9], dtype=np.float64).reshape(-1, 1),
            np.asarray(data[:, 12], dtype=np.float64).reshape(-1, 1),
            np.asarray(data[:, 11], dtype=np.float64).reshape(-1, 1),
            residual.reshape(-1, 1),
            one_hot_system(systems),
        ]
    )


def build_oapb_features_np(sol: Dict) -> np.ndarray:
    return np.hstack([build_fc_features_np(sol), one_hot_occlusion(sol["occlusion_state"])])


def collect_feature_stats(sols: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
    all_feat = np.vstack([build_oapb_features_np(sol) for sol in sols])
    mean = all_feat.mean(axis=0)
    std = all_feat.std(axis=0)
    std[std == 0.0] = 1.0
    return mean, std
