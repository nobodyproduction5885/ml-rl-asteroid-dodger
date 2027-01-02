"""Explicit accelerator selection and verification for headless experiments."""

import os
from time import perf_counter

import torch

DEVICES = ("auto", "cpu", "cuda")


def select_device(request):
    if request not in DEVICES:
        raise ValueError("Unknown training device")
    if request == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available() or not torch.version.cuda:
        if request == "cuda":
            raise RuntimeError(
                f"NVIDIA CUDA required, unavailable with PyTorch {torch.__version__}"
            )
        return torch.device("cpu")
    # Configure before creating the first cuBLAS handle in the CLI process.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    return torch.device("cuda", torch.cuda.current_device())


def describe(device):
    info = dict(device=str(device), torch=str(torch.__version__))
    if device.type == "cuda":
        info.update(
            name=torch.cuda.get_device_name(device),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
        )
    return info


class TrainingMeter:
    """Verify an actual optimizer update on the requested device."""

    def __init__(self, model, device):
        self.device = device
        self.before = [p.detach().clone() for p in model.parameters()]
        if not self.before or any(p.device != device for p in self.before):
            raise ValueError("Training device mismatch")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        self.start = perf_counter()

    @torch.no_grad()
    def finish(self, model):
        device = self.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = perf_counter() - self.start
        params = list(model.parameters())
        if any(p.device != device or not torch.isfinite(p).all() for p in params):
            raise ValueError("Invalid trained parameters")
        if all(torch.equal(p, q) for p, q in zip(params, self.before, strict=True)):
            raise ValueError("No parameter update")
        info = describe(device)
        info.update(seconds=round(elapsed, 6), weights_changed=True)
        if device.type == "cuda":
            info["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        return info
