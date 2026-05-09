"""
Main benchmark for AnySplat on ScanNet++ DSLR: efficiency and self-recon photometric across S.

Tensors follow (B, S, C, H, W). Status lines use '!' prefix for grep.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from anysplat.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from anysplat.model.model.anysplat import AnySplat
from anysplat.utils.image import process_image
from datetime import datetime
from einops import rearrange
from pathlib import Path
import argparse
import gc
import hashlib
import json
import platform
import secrets
import socket
import subprocess
import time
import torch

SCHEMA_VERSION = 4
STOP_REASONS = frozenset({"sweep_done", "scene_exhausted"})
SEED = 0xAAA
WEIGHTS_DIR = "/home/3dv_25/shared/hdd_vg/projects/lhjiang/anysplat"
SCANNETPP_ROOT = Path("/home/3dv_25/shared/hdd_vg/datasets/ScanNetpp")
SPLIT = "splits/nvs_test.txt"
RGB_SUBDIR = Path("dslr/resized_undistorted_images")
SCRIPT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = SCRIPT_ROOT / ".logs/benchmark"
DEFAULT_SWEEP = tuple(8 * i for i in range(1, 10))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "-k",
        "--num-scenes",
        type=int,
        default=-1,
        help="Number of scenes to sample from the split. -1 (default) means all scenes.",
    )
    p.add_argument(
        "-s",
        "--exact-s",
        type=int,
        nargs="+",
        default=list(DEFAULT_SWEEP),
        help="Exact sequence sizes S to benchmark, in given order. Run will OOM if any S is too large.",
    )
    p.add_argument(
        "--output-tag",
        type=str,
        default=None,
        help="Suffix on the output filename to disambiguate concurrent runs.",
    )
    args = p.parse_args()
    if args.num_scenes == 0 or args.num_scenes < -1:
        p.error("--num-scenes must be >= 1 or -1 (all)")
    if any(s < 1 for s in args.exact_s):
        p.error("--exact-s entries must be >= 1")
    return args


def stratified_temporal_bin_sample(num_frames: int, s_target: int) -> torch.Tensor:
    """One uniform-random index per equal-width bin over [0, num_frames)."""
    if s_target >= num_frames:
        return torch.arange(num_frames)
    boundaries = torch.linspace(0, num_frames, s_target + 1).long()
    lows, highs = boundaries[:-1], boundaries[1:]
    spans = (highs - lows).clamp(min=1)
    return lows + (torch.rand(s_target) * spans.float()).long().clamp(max=spans - 1)


def load_scene_frames(scene_root: Path) -> tuple[list[Path], torch.Tensor]:
    """Read NerfStudio JSON, drop is_bad frames, return (image_paths, gt_extr_w2c).

    gt_extr_w2c shape (N, 3, 4) OpenCV W2C, derived from OpenGL C2W via flip+inverse.
    """
    json_path = scene_root / "dslr" / "nerfstudio" / "transforms_undistorted.json"
    rgb_dir = scene_root / RGB_SUBDIR
    data = json.loads(json_path.read_bytes())
    flip = torch.tensor([[1.0, -1.0, -1.0, 1.0]])

    image_paths: list[Path] = []
    extrs: list[torch.Tensor] = []
    for frame in data["frames"]:
        if frame.get("is_bad", False):
            continue
        image_paths.append(rgb_dir / frame["file_path"])
        c2w_gl = torch.tensor(frame["transform_matrix"], dtype=torch.float32)[:3] * flip
        R = c2w_gl[:, :3]
        t = c2w_gl[:, 3:4]
        Rt = R.transpose(-1, -2)
        extrs.append(torch.cat([Rt, -Rt @ t], dim=-1))  # W2C (3, 4)
    return image_paths, torch.stack(extrs)


def pose_auc_30(pred_w2c: torch.Tensor, gt_w2c: torch.Tensor) -> float:
    """(B, S, 3, 4) W2C float32 -> mean accuracy at integer thresholds 1..30 deg."""
    B, S = pred_w2c.shape[:2]
    if S < 2:
        return float("nan")
    i, j = torch.triu_indices(S, S, 1, device=pred_w2c.device)

    def _inv(E: torch.Tensor) -> torch.Tensor:
        R, t = E[..., :3], E[..., 3:4]
        Rt = R.transpose(-1, -2)
        return torch.cat([Rt, -Rt @ t], dim=-1)

    def _rel(A: torch.Tensor, B_: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Bi = _inv(B_)
        R_a, t_a = A[..., :3], A[..., 3:4]
        R_b, t_b = Bi[..., :3], Bi[..., 3:4]
        return R_a @ R_b, R_a @ t_b + t_a

    R_p, t_p = _rel(pred_w2c[:, i], pred_w2c[:, j])
    R_g, t_g = _rel(gt_w2c[:, i], gt_w2c[:, j])
    cos = ((R_p.transpose(-1, -2) @ R_g).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5
    r_ang = cos.clamp(-1, 1).acos()

    eps = torch.finfo(t_p.dtype).eps
    dot = (t_p * t_g).sum(-2).squeeze(-1)
    norm = (t_p.norm(dim=-2) * t_g.norm(dim=-2)).squeeze(-1).clamp(min=eps)
    t_ang = (dot / norm).abs().clamp(max=1.0).acos()

    deg = torch.maximum(r_ang, t_ang).rad2deg()
    bins = torch.arange(1, 31, device=deg.device)
    return (deg.unsqueeze(-1) < bins).float().mean().item()


def benchmark_at_s(
    model: AnySplat,
    image_paths: list[Path],
    gt_extr_w2c: torch.Tensor,
    num_frames: int,
    s: int,
) -> dict:
    indices = stratified_temporal_bin_sample(num_frames, s)
    images = (
        torch.stack(
            [
                (process_image(str(image_paths[int(i)])) + 1).mul(0.5).clamp(0, 1)
                for i in indices
            ],
            dim=0,
        )
        .unsqueeze(0)
        .to("cuda", non_blocking=True)
    )

    # cuDNN.benchmark caches algorithm per (shape, dtype, device); each new S triggers a search.
    # The warmup forward absorbs that cost so the timed forward measures steady-state latency.
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        _ = model(images)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev_start.record()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        enc_out, dec_out = model(images)
    ev_end.record()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    gpu = ev_start.elapsed_time(ev_end) / 1000.0
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_reserved = torch.cuda.max_memory_reserved() / 2**30

    gt_flat = rearrange(images, "b s c h w -> (b s) c h w")
    pr_flat = rearrange(dec_out.color, "b s c h w -> (b s) c h w")
    psnr = compute_psnr(gt_flat, pr_flat).mean().item()
    ssim = compute_ssim(gt_flat, pr_flat).mean().item()
    lpips = compute_lpips(gt_flat, pr_flat).mean().item()

    pred_c2w = enc_out.pred_context_pose["extrinsic"].float()  # (B, S, 4, 4) C2W
    R = pred_c2w[..., :3, :3]
    t = pred_c2w[..., :3, 3:4]
    Rt = R.transpose(-1, -2)
    pred_w2c = torch.cat([Rt, -Rt @ t], dim=-1)  # (B, S, 3, 4) W2C
    gt_w2c = (
        gt_extr_w2c.index_select(0, indices.to(gt_extr_w2c.device))
        .unsqueeze(0)
        .to(pred_w2c.device)
    )
    auc30 = pose_auc_30(pred_w2c, gt_w2c)

    valid_count = enc_out.infos["valid_count"]
    return {
        "s": s,
        "indices": indices.tolist(),
        "time_wall_s": wall,
        "time_gpu_s": gpu,
        "peak_mem_alloc_gib": peak_alloc,
        "peak_mem_reserved_gib": peak_reserved,
        "psnr": psnr,
        "ssim": ssim,
        "lpips": lpips,
        "pose_auc_30": auc30,
        "gaussian_count": int(valid_count.sum().item()),
        "scene_scale": float(enc_out.infos["scene_scale"].item()),
        "voxelize_ratio": float(enc_out.infos["voxelize_ratio"]),
    }


def git_versions(repo: Path) -> dict:
    def _run(cmd: list[str]) -> str | None:
        try:
            return subprocess.check_output(
                cmd, cwd=repo, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    raw = _run(["git", "submodule", "status"]) or ""
    submodules: dict[str, dict] = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        marker, body = line[0], line[1:].strip()
        parts = body.split(" ", 2)
        if len(parts) >= 2:
            sha, name = parts[0], parts[1]
            submodules[name] = {"sha": sha, "marker": marker}
    return {
        "root_head": _run(["git", "rev-parse", "HEAD"]),
        "root_branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "root_dirty": bool(_run(["git", "status", "--porcelain"])),
        "submodules": submodules,
    }


def weights_sha256(weights_dir: str) -> str | None:
    safetensors = Path(weights_dir) / "model.safetensors"
    if not safetensors.exists():
        return None
    try:
        h = hashlib.sha256()
        with safetensors.open("rb") as f:
            for chunk in iter(lambda: f.read(2**20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def env_metadata(model: AnySplat) -> dict:
    cfg = model.encoder.cfg if hasattr(model.encoder, "cfg") else None
    return {
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name("cuda"),
        "gpu_capability": ".".join(
            str(x) for x in torch.cuda.get_device_capability("cuda")
        ),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "encoder_pred_head_type": getattr(cfg, "pred_head_type", None),
        "encoder_voxelize": getattr(cfg, "voxelize", None),
        "encoder_distill": bool(getattr(model.encoder, "distill", False)),
        "encoder_intermediate_layer_idx": list(
            getattr(cfg, "intermediate_layer_idx", []) or []
        ),
    }


def sweep_scene(
    model: AnySplat, scene_root: Path, scene_id: str, sweep: list[int]
) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    image_paths, gt_extr_w2c = load_scene_frames(scene_root)
    num_frames = len(image_paths)
    print(f"!Scene {scene_id}  total_frames={num_frames}", flush=True)

    history: list[dict] = []
    stop_reason = "sweep_done"
    for s in sweep:
        if s > num_frames:
            stop_reason = "scene_exhausted"
            print(f"!S={s} > scene frames {num_frames} -- stop", flush=True)
            break
        r = benchmark_at_s(model, image_paths, gt_extr_w2c, num_frames, s)
        history.append(r)
        print(
            f"!S={s}: wall={r['time_wall_s']:.3f}s gpu={r['time_gpu_s']:.3f}s  "
            f"alloc={r['peak_mem_alloc_gib']:.2f}/reserved={r['peak_mem_reserved_gib']:.2f} GiB  "
            f"psnr={r['psnr']:.2f} ssim={r['ssim']:.3f} lpips={r['lpips']:.3f} auc30={r['pose_auc_30']:.3f}  "
            f"gs={r['gaussian_count']}",
            flush=True,
        )

    assert stop_reason in STOP_REASONS, stop_reason
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "scene_id": scene_id,
        "total_frames": num_frames,
        "stop_reason": stop_reason,
        "executed_s_list": [r["s"] for r in history],
        "sweep": history,
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False

    timestamp_start = datetime.now().astimezone().isoformat()
    _, total = torch.cuda.mem_get_info("cuda")
    print(f"!GPU total {total / 2**30:.2f} GiB  seed=0x{SEED:X}")

    model = AnySplat.from_pretrained(WEIGHTS_DIR).to("cuda").eval()
    for p in model.parameters():
        p.requires_grad = False
    if hasattr(model.encoder, "distill"):
        model.encoder.distill = False
    print(
        f"!Model loaded {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params"
    )

    with torch.inference_mode():
        dummy = torch.zeros(1, 3, 64, 64, device="cuda")
        _ = compute_lpips(dummy, dummy)
    torch.cuda.synchronize()

    split_path = SCANNETPP_ROOT / SPLIT
    split_bytes = split_path.read_bytes()
    scenes = [s.strip() for s in split_bytes.decode().splitlines() if s.strip()]
    n_take = len(scenes) if args.num_scenes == -1 else min(args.num_scenes, len(scenes))
    if args.num_scenes > len(scenes):
        print(
            f"!warn num_scenes={args.num_scenes} > split size {len(scenes)}; capping to {n_take}",
            flush=True,
        )
    perm = torch.randperm(len(scenes))[:n_take].tolist()
    selected = [scenes[i] for i in perm]
    print(f"!Scenes ({n_take} of {len(scenes)}): {selected}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = (
        args.output_tag
        if args.output_tag
        else (
            f"{datetime.now().strftime('%Y%m%dT%H%M%S')}_{os.getpid()}_{secrets.token_hex(4)}"
        )
    )
    out_path = OUT_DIR / f"scannetpp_dslr_{suffix}.json"
    partial_dir = OUT_DIR / "partial" / suffix
    assert not partial_dir.exists(), f"partial dir collision: {partial_dir}"
    partial_dir.mkdir(parents=True)

    scene_results: list[dict] = []
    completed = False
    try:
        for sc in selected:
            result = sweep_scene(
                model,
                SCANNETPP_ROOT / "data" / sc,
                sc,
                args.exact_s,
            )
            (partial_dir / f"{sc}.json").write_text(json.dumps(result, indent=2))
            scene_results.append(result)
        completed = True
    finally:
        out_path.write_text(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "seed": SEED,
                    "split": SPLIT,
                    "split_file_sha256": hashlib.sha256(split_bytes).hexdigest(),
                    "rgb_subdir": str(RGB_SUBDIR),
                    "weights_dir": WEIGHTS_DIR,
                    "weights_sha256": weights_sha256(WEIGHTS_DIR),
                    "exact_s": args.exact_s,
                    "gpu_total_gib": total / 2**30,
                    "photometric_protocol": "self_reconstruction_at_predicted_context_pose_per_input_frame",
                    "metric_inputs_in_unit_range_assumption": True,
                    "wall_time_definition": "perf_counter delta around model.forward + cuda.synchronize",
                    "peak_mem_alloc_gib_scope": "single_forward_post_warmup",
                    "timed_path": "encoder_plus_decoder",
                    "stat_aggregation": "cross_scene_mean_std_at_postprocess",
                    "env": env_metadata(model),
                    "git": git_versions(SCRIPT_ROOT),
                    "timestamp_start": timestamp_start,
                    "timestamp_end": datetime.now().astimezone().isoformat(),
                    "completed": completed,
                    "scenes": scene_results,
                },
                indent=2,
            )
        )
        print(f"!Saved {out_path}  completed={completed}")


if __name__ == "__main__":
    main()
