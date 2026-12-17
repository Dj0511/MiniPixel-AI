"""Hardware inspection and configurable project settings for MiniPixel AI.

Separates resource/hardware configuration from model architecture and diffusion
hyperparameters so training settings can adapt to CPU or limited-VRAM GPUs
without changing model code.
"""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class HardwareInfo:
    """Snapshot of detected Python, CPU, RAM, and GPU capabilities."""

    python_version: str
    python_executable: str
    os_name: str
    cpu_logical_cores: int
    ram_total_gb: Optional[float]
    ram_available_gb: Optional[float]
    torch_installed: bool
    torch_version: Optional[str]
    cuda_available: bool
    cuda_version: Optional[str]
    gpu_count: int
    gpu_name: Optional[str]
    gpu_vram_mb: Optional[int]
    nvidia_driver_gpu_name: Optional[str]
    nvidia_driver_vram_mb: Optional[int]


@dataclass
class PathConfig:
    """Project-relative directory paths (resolved from project root)."""

    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    outputs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs")
    samples_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "samples")
    generated_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "outputs" / "samples" / "generated"
    )
    checkpoints_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "outputs" / "checkpoints"
    )
    logs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "logs")

    def ensure_dirs(self) -> None:
        """Create all configured directories if they do not exist."""
        for path in (
            self.data_dir,
            self.outputs_dir,
            self.samples_dir,
            self.generated_dir,
            self.checkpoints_dir,
            self.logs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class DataConfig:
    """Dataset configuration (CIFAR-10 resized to 16x16 RGB)."""

    dataset_name: str = "CIFAR10"
    image_size: int = 16
    channels: int = 3
    val_fraction: float = 0.1
    seed: int = 42
    horizontal_flip: bool = False


@dataclass
class ModelConfig:
    """Lightweight U-Net architecture parameters (~1-5M parameters)."""

    in_channels: int = 3
    out_channels: int = 3
    base_channels: int = 64
    channel_mults: tuple[int, ...] = (1, 2, 2)
    num_res_blocks: int = 2
    time_embed_dim: int = 128
    dropout: float = 0.1


@dataclass
class DiffusionConfig:
    """DDPM noise schedule and sampling parameters."""

    timesteps: int = 1000
    beta_schedule: str = "linear"
    beta_start: float = 1e-4
    beta_end: float = 0.02


@dataclass
class ResourceConfig:
    """Hardware-dependent execution and resource settings."""

    profile_name: str = "cpu_fallback"
    device: str = "cpu"
    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = False
    use_amp: bool = False


@dataclass
class TrainingConfig:
    """Training loop hyperparameters."""

    epochs: int = 30
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    ema_decay: float = 0.999
    grad_clip_norm: float = 1.0
    sample_interval_epochs: int = 5
    checkpoint_interval_epochs: int = 5
    num_eval_samples: int = 64
    seed: int = 42


@dataclass
class ProjectConfig:
    """Top-level configuration container for MiniPixel AI."""

    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    resources: ResourceConfig = field(default_factory=ResourceConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary with string paths."""
        raw = asdict(self)
        raw["paths"] = {k: str(v) for k, v in raw["paths"].items()}
        raw["model"]["channel_mults"] = list(self.model.channel_mults)
        return raw

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ProjectConfig":
        """Construct a ProjectConfig from a nested dictionary, keeping defaults for omitted keys."""
        cfg = cls()
        if "paths" in raw and isinstance(raw["paths"], dict):
            for key, val in raw["paths"].items():
                if hasattr(cfg.paths, key) and val is not None:
                    p = Path(val)
                    setattr(cfg.paths, key, p if p.is_absolute() else PROJECT_ROOT / p)
        if "data" in raw and isinstance(raw["data"], dict):
            for key, val in raw["data"].items():
                if hasattr(cfg.data, key):
                    setattr(cfg.data, key, val)
        if "model" in raw and isinstance(raw["model"], dict):
            for key, val in raw["model"].items():
                if hasattr(cfg.model, key):
                    if key == "channel_mults":
                        val = tuple(int(x) for x in val)
                    setattr(cfg.model, key, val)
        if "diffusion" in raw and isinstance(raw["diffusion"], dict):
            for key, val in raw["diffusion"].items():
                if hasattr(cfg.diffusion, key):
                    setattr(cfg.diffusion, key, val)
        if "resources" in raw and isinstance(raw["resources"], dict):
            for key, val in raw["resources"].items():
                if hasattr(cfg.resources, key):
                    setattr(cfg.resources, key, val)
        if "training" in raw and isinstance(raw["training"], dict):
            for key, val in raw["training"].items():
                if hasattr(cfg.training, key):
                    setattr(cfg.training, key, val)
        return cfg


def _parse_yaml_scalar(text: str) -> Any:
    """Parse a scalar or inline list value for the built-in YAML fallback."""
    val = text.strip()
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in inner.split(",")]
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    lower = val.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("null", "none", "~"):
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _simple_yaml_load(content: str) -> dict[str, Any]:
    """Minimal nested YAML reader used when PyYAML is not installed."""
    result: dict[str, Any] = {}
    current_section: Optional[str] = None
    for raw_line in content.splitlines():
        # Strip inline comments outside quotes
        in_quote = False
        quote_char = ""
        cleaned_chars: list[str] = []
        for ch in raw_line:
            if ch in ('"', "'") and (not in_quote or ch == quote_char):
                in_quote = not in_quote
                quote_char = ch if in_quote else ""
            elif ch == "#" and not in_quote:
                break
            cleaned_chars.append(ch)
        line = "".join(cleaned_chars).rstrip()
        if not line.strip():
            continue

        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            raise ValueError(f"Invalid YAML line: {raw_line}")
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        if indent == 0 and rest == "":
            result[key] = {}
            current_section = key
        elif indent > 0 and current_section is not None:
            result[current_section][key] = _parse_yaml_scalar(rest)
        else:
            result[key] = _parse_yaml_scalar(rest)
            current_section = None
    return result


def load_config_yaml(path: Path) -> ProjectConfig:
    """Load ProjectConfig from a YAML file (using PyYAML if installed, else fallback)."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # noqa: PLC0415

        data = yaml.safe_load(text) or {}
    except ImportError:
        data = _simple_yaml_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at root of {path}")
    cfg = ProjectConfig.from_dict(data)
    # Fall back gracefully to CPU if config requests CUDA on a CPU-only machine
    if cfg.resources.device == "cuda":
        try:
            import torch  # noqa: PLC0415

            if not torch.cuda.is_available():
                cfg.resources.device = "cpu"
                cfg.resources.pin_memory = False
                cfg.resources.use_amp = False
        except ImportError:
            pass
    return cfg


def _get_ram_gb() -> tuple[Optional[float], Optional[float]]:
    """Return (total_ram_gb, available_ram_gb) without external dependencies."""
    if sys.platform == "win32":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                gb = 1024**3
                return (
                    round(status.ullTotalPhys / gb, 2),
                    round(status.ullAvailPhys / gb, 2),
                )
        except OSError:
            return None, None

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                key = parts[0].strip()
                num = parts[1].strip().split()[0]
                if num.isdigit():
                    values[key] = int(num)
        kb_to_gb = 1024**2
        total = values.get("MemTotal")
        avail = values.get("MemAvailable", values.get("MemFree"))
        return (
            round(total / kb_to_gb, 2) if total is not None else None,
            round(avail / kb_to_gb, 2) if avail is not None else None,
        )

    return None, None


def _query_nvidia_smi() -> tuple[Optional[str], Optional[int]]:
    """Query GPU name and total VRAM (MiB) via nvidia-smi if available."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None, None

    if result.returncode != 0 or not result.stdout.strip():
        return None, None

    first_line = result.stdout.strip().splitlines()[0]
    parts = [part.strip() for part in first_line.split(",")]
    if len(parts) < 2:
        return None, None

    name = parts[0]
    try:
        vram_mb = int(float(parts[1]))
    except ValueError:
        vram_mb = None
    return name, vram_mb


def inspect_hardware() -> HardwareInfo:
    """Detect Python, CPU, RAM, PyTorch, and GPU hardware details."""
    ram_total_gb, ram_available_gb = _get_ram_gb()
    driver_gpu_name, driver_vram_mb = _query_nvidia_smi()

    torch_installed = False
    torch_version: Optional[str] = None
    cuda_available = False
    cuda_version: Optional[str] = None
    gpu_count = 0
    gpu_name: Optional[str] = None
    gpu_vram_mb: Optional[int] = None

    try:
        import torch  # noqa: PLC0415

        torch_installed = True
        torch_version = str(torch.__version__)
        cuda_available = bool(torch.cuda.is_available())
        cuda_version = torch.version.cuda
        if cuda_available:
            gpu_count = int(torch.cuda.device_count())
            props = torch.cuda.get_device_properties(0)
            gpu_name = str(props.name)
            gpu_vram_mb = int(props.total_memory // (1024 * 1024))
    except ImportError:
        pass

    return HardwareInfo(
        python_version=platform.python_version(),
        python_executable=sys.executable,
        os_name=platform.platform(),
        cpu_logical_cores=os.cpu_count() or 1,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        torch_installed=torch_installed,
        torch_version=torch_version,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        gpu_count=gpu_count,
        gpu_name=gpu_name,
        gpu_vram_mb=gpu_vram_mb,
        nvidia_driver_gpu_name=driver_gpu_name,
        nvidia_driver_vram_mb=driver_vram_mb,
    )


def recommend_config(hw: Optional[HardwareInfo] = None) -> ProjectConfig:
    """Build a hardware-appropriate ProjectConfig from detected system specs.

    Resource settings adapt to GPU VRAM, system RAM, and OS multiprocessing behavior
    while keeping model/diffusion structure cleanly configurable.
    """
    if hw is None:
        hw = inspect_hardware()

    # On Windows or systems with <= 12 GB RAM, DataLoader workers spawn separate Python
    # processes that duplicate PyTorch memory (~300-500 MB each). Since 16x16 CIFAR-10
    # is tiny, num_workers=0 avoids RAM pressure and spawn overhead.
    low_ram = hw.ram_total_gb is not None and hw.ram_total_gb <= 12.0
    safe_workers = 0 if (sys.platform == "win32" or low_ram) else min(4, max(1, hw.cpu_logical_cores // 2))

    if hw.cuda_available and hw.gpu_vram_mb is not None:
        vram_mb = hw.gpu_vram_mb
        if vram_mb < 6000:
            # 4 GB VRAM class (e.g., RTX 3050 Laptop GPU)
            resources = ResourceConfig(
                profile_name="cuda_4gb_compact",
                device="cuda",
                batch_size=64,
                num_workers=safe_workers,
                pin_memory=True,
                use_amp=True,
            )
            model = ModelConfig(base_channels=64, channel_mults=(1, 2, 2), num_res_blocks=2)
            training = TrainingConfig(epochs=40, sample_interval_epochs=5, checkpoint_interval_epochs=5)
        else:
            # 8+ GB VRAM class
            resources = ResourceConfig(
                profile_name="cuda_standard",
                device="cuda",
                batch_size=128,
                num_workers=safe_workers,
                pin_memory=True,
                use_amp=True,
            )
            model = ModelConfig(base_channels=96, channel_mults=(1, 2, 2), num_res_blocks=2)
            training = TrainingConfig(epochs=50, sample_interval_epochs=5, checkpoint_interval_epochs=5)
    else:
        # CPU fallback profile: smaller model & batch size so experiments finish quickly
        resources = ResourceConfig(
            profile_name="cpu_fallback",
            device="cpu",
            batch_size=32,
            num_workers=0,
            pin_memory=False,
            use_amp=False,
        )
        model = ModelConfig(base_channels=48, channel_mults=(1, 2, 2), num_res_blocks=2)
        training = TrainingConfig(epochs=15, sample_interval_epochs=3, checkpoint_interval_epochs=5)

    return ProjectConfig(
        model=model,
        resources=resources,
        training=training,
    )
