"""Load the K1 checkpoint used by both paired comparisons and the interactive planner."""

from pathlib import Path

import numpy as np
import torch

from jepa import data
from jepa.model import ModelConfig, PlusJEPA

from .graph import static_path


def restore(path=data.BEST, device="cuda", batch=64, amp=False):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path}. Run train.py or supply --checkpoint.")
    if batch < 1:
        raise ValueError("batch must be positive")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check PyTorch or choose --device cpu.")
    if amp and (dev.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("--bf16 requires a BF16-capable CUDA device")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.set_float32_matmul_precision("highest")
    if dev.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False

    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    if (
        cfg.get("schema") != "plus_k1.train.v1"
        or cfg.get("smoke", False)
        or (cfg["K"], cfg["H"], cfg["history"]) != (1, 10, 5)
    ):
        raise ValueError("Expected a K1 H10 checkpoint with five input frames")
    if cfg["hashes"] != {k: v["sha256"] for k, v in data.meta()["files"].items()}:
        raise ValueError("The checkpoint and generated dataset have different hashes.")
    net = PlusJEPA(ModelConfig(**cfg["model"]))
    net.load_state_dict(ck["model"], strict=True)
    info = {
        "step": int(ck["step"]),
        "sha256": data.digest(path),
        "torch": str(torch.__version__),
        "precision": "bf16" if amp else "fp32",
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "reference": "goal",
        "batch": batch,
        "model": cfg["model"],
        "schema": cfg["schema"],
    }
    del ck
    print(
        f"K1 H10 | step {info['step']} | {info['device']} | {info['precision']} | {info['sha256'][:12]}",
        flush=True,
    )
    return Frozen(net, dev, batch, amp), info


class Frozen:
    def __init__(self, net, device, batch=64, amp=False):
        self.device = torch.device(device)
        self.net = net.to(self.device).eval().requires_grad_(False)
        self.batch = batch
        self.amp = amp

    @torch.inference_mode()
    def __call__(self, images, geometry, robot):
        """Forecast joint destination occupancy and incoming motion along the reference."""
        commands = static_path(geometry, robot)
        forecasts = []
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            for first in range(0, len(images), self.batch):
                indices = slice(first, first + self.batch)
                x = torch.from_numpy(np.ascontiguousarray(images[indices])).to(self.device)
                a = torch.from_numpy(np.ascontiguousarray(commands[indices])).to(self.device)
                p = self.net.forecast(x, a).motion_joint
                forecasts.append(p.reshape(-1, 10, 64, 5).cpu().numpy())
        flow = np.concatenate(forecasts)
        if not np.isfinite(flow).all() or flow.min() < 0 or flow.sum(-1).max() > 1 + 1e-5:
            raise ArithmeticError("Invalid occupancy and motion distribution")
        return flow
