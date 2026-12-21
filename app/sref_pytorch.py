"""CPU-fast deterministic sref -> (32, 768) speaker embedding resolver & exporter.

Mirrors p1atdev/Irodori-TTS-v5-Small-Sref-Demo's ``sref_core.py`` while also
supporting MT19937_64 compatibility mode (matching ``speech.cpp`` / ``app.sref_prior``).
Runs strictly on CPU (0 MiB VRAM).
"""

from __future__ import annotations

import json
import math
import shutil
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors_file

from .config import HF_CACHE_DIR, SREF_V5_WEIGHTS_DIR
from .sref_prior import SrefPrior, normalize_sref_str, parse_sref_spec

SREF_SPACE_REPO_ID = "p1atdev/Irodori-TTS-v5-Small-Sref-Demo"
SREF_PRIOR_MODES = ("p2_gmm_compat", "p2_gmm_demo", "p3c_flow")
SrefPriorMode = Literal["p2_gmm_compat", "p2_gmm_demo", "p3c_flow"]

SREF_WEIGHT_FILES: dict[str, dict[str, Any]] = {
    "P2_gmm.npz": {
        "repo_filename": "weights/P2_gmm.npz",
        "approx_mb": 0.02,
        "required_for": ("p2_gmm_compat", "p2_gmm_demo"),
    },
    "P3c_knn_mixup_flow.pt": {
        "repo_filename": "weights/P3c_knn_mixup_flow.pt",
        "approx_mb": 3.5,
        "required_for": ("p3c_flow",),
    },
    "decoder_only.pt": {
        "repo_filename": "weights/decoder_only.pt",
        "approx_mb": 98.3,
        "required_for": ("p2_gmm_compat", "p2_gmm_demo", "p3c_flow"),
    },
}

SPEAKER_EMBEDDING_KEY = "speaker_embedding"
SPEAKER_EMBED_SUFFIX = ".speaker.safetensors"


def _inv_softplus(y: torch.Tensor, min_val: float = 1e-4) -> torch.Tensor:
    y_clamped = y.clamp_min(min_val)
    return torch.log(torch.expm1(y_clamped))


@dataclass
class BottleneckConfig:
    num_chars: int = 928
    latent_dim: int = 64
    num_tokens: int = 32
    speaker_dim: int = 768
    hidden_dim_1: int = 512
    hidden_dim_2: int = 1024
    noise_std: float = 0.08
    code_init_std: float = 0.25
    out_init_std: float = 0.005
    use_rms_calibration: bool = True


class CanonicalSpeakerBottleneck(nn.Module):
    """Maps a 64-d speaker latent code ``u`` to aligned ``(32, 768)`` speaker tokens."""

    def __init__(self, cfg: BottleneckConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.char_codes = nn.Embedding(cfg.num_chars, cfg.latent_dim)
        self.mean_anchor = nn.Parameter(
            torch.zeros(cfg.num_tokens, cfg.speaker_dim, dtype=torch.float32)
        )
        self.fc1 = nn.Linear(cfg.latent_dim, cfg.hidden_dim_1)
        self.ln1 = nn.LayerNorm(cfg.hidden_dim_1)
        self.fc2 = nn.Linear(cfg.hidden_dim_1, cfg.hidden_dim_2)
        self.ln2 = nn.LayerNorm(cfg.hidden_dim_2)
        self.fc_out = nn.Linear(cfg.hidden_dim_2, cfg.num_tokens * cfg.speaker_dim)
        if cfg.use_rms_calibration:
            init_rms = torch.full((cfg.num_tokens,), 0.707, dtype=torch.float32)
            self.rms_scale_logits = nn.Parameter(
                _inv_softplus(init_rms).view(1, cfg.num_tokens, 1)
            )
        else:
            self.register_parameter("rms_scale_logits", None)

    @torch.no_grad()
    def decode(self, u: torch.Tensor) -> torch.Tensor:
        squeeze = False
        if u.ndim == 1:
            u = u.unsqueeze(0)
            squeeze = True
        if u.ndim != 2 or u.shape[1] != self.cfg.latent_dim:
            raise ValueError(
                f"Expected latent u shape (B, {self.cfg.latent_dim}), got {tuple(u.shape)}"
            )
        h = F.silu(self.ln1(self.fc1(u)))
        h = F.silu(self.ln2(self.fc2(h)))
        delta = self.fc_out(h).view(u.shape[0], self.cfg.num_tokens, self.cfg.speaker_dim)
        raw = self.mean_anchor.unsqueeze(0) + delta
        if self.rms_scale_logits is not None:
            raw_rms = raw.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            target_rms = F.softplus(self.rms_scale_logits)
            out = raw * (target_rms / raw_rms)
        else:
            out = raw
        return out[0] if squeeze else out

    @classmethod
    def load_checkpoint(
        cls,
        path: Path | str,
        *,
        device: str | torch.device = "cpu",
    ) -> CanonicalSpeakerBottleneck:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = BottleneckConfig(**payload["config"])
        model = cls(cfg=cfg)
        fmt = payload.get("format", "full")
        if fmt == "decoder_only":
            missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
            if unexpected or any(m != "char_codes.weight" for m in missing):
                raise RuntimeError(
                    f"Unexpected keys loading decoder_only checkpoint: "
                    f"missing={missing}, unexpected={unexpected}"
                )
        else:
            model.load_state_dict(payload["state_dict"])
        model.to(device=device).eval()
        return model


class F0BalancedGMMPrior:
    """4-band balanced diagonal GMM prior in 64-d space (P2_gmm.npz)."""

    def __init__(
        self,
        band_weights: list[np.ndarray],
        band_means: list[np.ndarray],
        band_stds: list[np.ndarray],
    ) -> None:
        self.band_weights = [np.asarray(x, dtype=np.float32) for x in band_weights]
        self.band_means = [np.asarray(x, dtype=np.float32) for x in band_means]
        self.band_stds = [np.asarray(x, dtype=np.float32) for x in band_stds]
        self.num_bands = len(self.band_weights)
        self.dim = int(self.band_means[0].shape[1])
        self._compat_prior = SrefPrior(
            latent_dim=self.dim,
            num_bands=self.num_bands,
            num_components=int(self.band_weights[0].shape[0]),
            weights=np.stack(self.band_weights, axis=0),
            means=np.stack(self.band_means, axis=0),
            stds=np.stack(self.band_stds, axis=0),
        )

    def sample_u_demo(self, seed: int, *, temperature: float = 1.0) -> np.ndarray:
        """Exact match to p1atdev's Sref-Demo Space (numpy PCG64)."""
        rng = np.random.default_rng(int(seed))
        band = int(rng.integers(0, self.num_bands))
        w = self.band_weights[band].astype(np.float64)
        w = w / w.sum()
        comp = int(rng.choice(len(w), p=w))
        eps = rng.standard_normal(self.dim).astype(np.float64)
        u = self.band_means[band][comp].astype(np.float64) + float(temperature) * (
            eps * self.band_stds[band][comp].astype(np.float64)
        )
        return u.astype(np.float32)

    def sample_u_compat(self, seed: int, *, temperature: float = 1.0) -> np.ndarray:
        """Exact match to speech.cpp / app.sref_prior (std::mt19937_64 + Box-Muller)."""
        return self._compat_prior.sample_u(int(seed), float(temperature))

    def blend_u_demo(
        self, seed_weights: Sequence[tuple[int, float]], *, temperature: float = 1.0
    ) -> np.ndarray:
        weights = np.array([float(w) for _, w in seed_weights], dtype=np.float64)
        w_sum = float(weights.sum())
        if abs(w_sum) <= 1e-12:
            raise ValueError("Sum of blend weights must be non-zero.")
        acc = np.zeros((self.dim,), dtype=np.float64)
        for (seed, _), w in zip(seed_weights, weights / w_sum, strict=True):
            acc += w * self.sample_u_demo(int(seed), temperature=temperature).astype(np.float64)
        out = acc.astype(np.float32)
        if not np.all(np.isfinite(out)):
            raise OverflowError("sref blend overflowed for these weights")
        return out

    def blend_u_compat(
        self, seed_weights: Sequence[tuple[int, float]], *, temperature: float = 1.0
    ) -> np.ndarray:
        return self._compat_prior.blend_u(seed_weights, float(temperature))

    @classmethod
    def load(cls, path: Path | str) -> F0BalancedGMMPrior:
        with np.load(path, allow_pickle=False) as d:
            nb = int(d["num_bands"])
            return cls(
                band_weights=[d[f"weights_{b}"] for b in range(nb)],
                band_means=[d[f"means_{b}"] for b in range(nb)],
                band_stds=[d[f"stds_{b}"] for b in range(nb)],
            )


def _sinusoidal_t_embed(t: torch.Tensor, dim: int = 128) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / float(max(1, half - 1))
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FlowResBlock(nn.Module):
    def __init__(self, width: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(width, width)
        self.t_proj = nn.Linear(width, width * 2)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.t_proj(t_emb).chunk(2, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.drop(F.silu(self.fc1(h)))
        h = self.fc2(h)
        return x + h


class FlowVelocityMLP(nn.Module):
    def __init__(
        self,
        dim: int = 64,
        width: int = 256,
        num_blocks: int = 3,
        t_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.t_dim = t_dim
        self.dropout = float(dropout)
        self.t_mlp = nn.Sequential(
            nn.Linear(t_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.in_proj = nn.Linear(dim, width)
        self.blocks = nn.ModuleList(
            [FlowResBlock(width, dropout=self.dropout) for _ in range(num_blocks)]
        )
        self.out_norm = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.t_mlp(_sinusoidal_t_embed(t, self.t_dim))
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, t_emb)
        return self.out_proj(F.silu(self.out_norm(h)))


class F0BalancedFlowPrior:
    """Continuous invertible F0-balanced Rectified Flow Matching prior in 64-d space (P3c)."""

    def __init__(
        self,
        velocity_net: FlowVelocityMLP,
        u_mean: np.ndarray,
        u_std: np.ndarray,
        *,
        num_ode_steps: int = 24,
        solver: str = "heun",
        prior_name: str = "f0_balanced_flow",
    ) -> None:
        self.net = velocity_net.eval()
        self.u_mean = np.asarray(u_mean, dtype=np.float32)
        self.u_std = np.asarray(u_std, dtype=np.float32)
        self.dim = int(self.u_mean.shape[0])
        self.num_ode_steps = int(num_ode_steps)
        self.solver = solver
        self.prior_name = prior_name

    @torch.no_grad()
    def sample_u(
        self,
        seed: int,
        *,
        temperature: float = 1.0,
        num_steps: int | None = None,
    ) -> np.ndarray:
        device = next(self.net.parameters()).device
        rng = np.random.default_rng(int(seed))
        x = (
            torch.from_numpy((rng.standard_normal(self.dim) * float(temperature)).astype(np.float32))
            .unsqueeze(0)
            .to(device)
        )
        steps = self.num_ode_steps if num_steps is None else int(num_steps)
        dt = 1.0 / float(steps)
        for i in range(steps):
            t0 = torch.full((1,), float(i) * dt, device=device, dtype=torch.float32)
            v0 = self.net(x, t0)
            if self.solver == "heun":
                x_euler = x + dt * v0
                t1 = torch.full((1,), float(i + 1) * dt, device=device, dtype=torch.float32)
                v1 = self.net(x_euler, t1)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x + dt * v0
        x_np = x[0].cpu().numpy()
        return (x_np * self.u_std + self.u_mean).astype(np.float32)

    def blend_u(
        self, seed_weights: Sequence[tuple[int, float]], *, temperature: float = 1.0
    ) -> np.ndarray:
        weights = np.array([float(w) for _, w in seed_weights], dtype=np.float64)
        w_sum = float(weights.sum())
        if abs(w_sum) <= 1e-12:
            raise ValueError("Sum of blend weights must be non-zero.")
        acc = np.zeros((self.dim,), dtype=np.float64)
        for (seed, _), w in zip(seed_weights, weights / w_sum, strict=True):
            acc += w * self.sample_u(int(seed), temperature=temperature).astype(np.float64)
        out = acc.astype(np.float32)
        if not np.all(np.isfinite(out)):
            raise OverflowError("sref blend overflowed for these weights")
        return out

    @classmethod
    def load(cls, path: Path | str, *, device: str | torch.device = "cpu") -> F0BalancedFlowPrior:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        net = FlowVelocityMLP(
            dim=int(payload["dim"]),
            width=int(payload["width"]),
            num_blocks=int(payload["num_blocks"]),
            t_dim=int(payload["t_dim"]),
            dropout=float(payload.get("dropout", 0.0)),
        )
        net.load_state_dict(payload["state_dict"])
        net.to(device).eval()
        return cls(
            velocity_net=net,
            u_mean=payload["u_mean"],
            u_std=payload["u_std"],
            num_ode_steps=int(payload["num_ode_steps"]),
            solver=str(payload.get("solver", "heun")),
            prior_name=str(payload.get("prior_name", "f0_balanced_flow")),
        )


def _normalize_prior_mode(prior_mode: str | None) -> SrefPriorMode:
    mode = str(prior_mode or "p2_gmm_compat").strip()
    if mode not in SREF_PRIOR_MODES:
        raise ValueError(
            f"Unknown sref prior_mode: {mode!r}. Expected one of {SREF_PRIOR_MODES}."
        )
    return mode  # type: ignore[return-value]


def _required_filenames_for_mode(prior_mode: str) -> list[str]:
    if prior_mode == "all":
        return list(SREF_WEIGHT_FILES.keys())
    mode = _normalize_prior_mode(prior_mode)
    return [
        fname for fname, meta in SREF_WEIGHT_FILES.items() if mode in meta["required_for"]
    ]


def get_sref_v5_asset_status(weights_dir: Path | None = None) -> dict[str, Any]:
    """Return local cache presence and size info for sref_v5 weight files (no network)."""
    target_dir = weights_dir or SREF_V5_WEIGHTS_DIR
    files_status: dict[str, dict[str, Any]] = {}
    all_cached = True
    total_bytes = 0
    for fname, meta in SREF_WEIGHT_FILES.items():
        path = target_dir / fname
        exists = path.is_file() and path.stat().st_size > 0
        size_bytes = int(path.stat().st_size) if exists else 0
        if exists:
            total_bytes += size_bytes
        else:
            all_cached = False
        files_status[fname] = {
            "filename": fname,
            "path": str(path),
            "cached": exists,
            "size_bytes": size_bytes,
            "approx_mb": meta["approx_mb"],
            "required_for": list(meta["required_for"]),
        }
    return {
        "repo_id": SREF_SPACE_REPO_ID,
        "repo_type": "space",
        "weights_dir": str(target_dir),
        "cached": all_cached,
        "total_bytes": total_bytes,
        "approx_mb": round(sum(float(m["approx_mb"]) for m in SREF_WEIGHT_FILES.values()), 1),
        "files": files_status,
    }


def ensure_sref_v5_weights(
    prior_mode: str = "all",
    *,
    download: bool = False,
    weights_dir: Path | None = None,
) -> dict[str, Path]:
    """Resolve local paths for sref_v5 weights, optionally downloading missing files."""
    target_dir = weights_dir or SREF_V5_WEIGHTS_DIR
    required = _required_filenames_for_mode(prior_mode)
    missing = [f for f in required if not ((target_dir / f).is_file() and (target_dir / f).stat().st_size > 0)]

    if missing and not download:
        raise FileNotFoundError(
            f"sref_v5 重みファイルが見つかりません（{target_dir}）: {', '.join(missing)}。"
            "設定またはモデル取得ボタンからダウンロードしてください。"
        )

    if missing:
        from huggingface_hub import hf_hub_download

        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in missing:
            repo_filename = SREF_WEIGHT_FILES[fname]["repo_filename"]
            cached_path = Path(
                hf_hub_download(
                    repo_id=SREF_SPACE_REPO_ID,
                    repo_type="space",
                    filename=repo_filename,
                    cache_dir=str(HF_CACHE_DIR / "hub"),
                )
            )
            dst = target_dir / fname
            tmp_dst = target_dir / f".{fname}.tmp"
            shutil.copy2(cached_path, tmp_dst)
            tmp_dst.replace(dst)

    return {fname: target_dir / fname for fname in required}


_CACHE_LOCK = threading.Lock()
_BOTTLENECK_CACHE: dict[tuple[str, int, int], CanonicalSpeakerBottleneck] = {}
_GMM_CACHE: dict[tuple[str, int, int], F0BalancedGMMPrior] = {}
_FLOW_CACHE: dict[tuple[str, int, int], F0BalancedFlowPrior] = {}


def _file_cache_key(path: Path) -> tuple[str, int, int]:
    resolved = path.resolve()
    st = resolved.stat()
    return (str(resolved), st.st_mtime_ns, st.st_size)


def _get_bottleneck(path: Path) -> CanonicalSpeakerBottleneck:
    key = _file_cache_key(path)
    with _CACHE_LOCK:
        cached = _BOTTLENECK_CACHE.get(key)
        if cached is not None:
            return cached
        model = CanonicalSpeakerBottleneck.load_checkpoint(path, device="cpu")
        _BOTTLENECK_CACHE.clear()
        _BOTTLENECK_CACHE[key] = model
        return model


def _get_gmm_prior(path: Path) -> F0BalancedGMMPrior:
    key = _file_cache_key(path)
    with _CACHE_LOCK:
        cached = _GMM_CACHE.get(key)
        if cached is not None:
            return cached
        prior = F0BalancedGMMPrior.load(path)
        _GMM_CACHE.clear()
        _GMM_CACHE[key] = prior
        return prior


def _get_flow_prior(path: Path) -> F0BalancedFlowPrior:
    key = _file_cache_key(path)
    with _CACHE_LOCK:
        cached = _FLOW_CACHE.get(key)
        if cached is not None:
            return cached
        prior = F0BalancedFlowPrior.load(path, device="cpu")
        _FLOW_CACHE.clear()
        _FLOW_CACHE[key] = prior
        return prior


def resolve_sref_embedding_with_modules(
    sref_str: str,
    *,
    bottleneck: CanonicalSpeakerBottleneck,
    gmm_prior: F0BalancedGMMPrior | None = None,
    flow_prior: F0BalancedFlowPrior | None = None,
    prior_mode: str = "p2_gmm_compat",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Resolve an ``sref:`` string into a float32 ``(32, 768)`` speaker embedding tensor."""
    mode = _normalize_prior_mode(prior_mode)
    norm_sref = normalize_sref_str(sref_str)
    if not norm_sref:
        raise ValueError("sref 文字列が空です。")
    spec = parse_sref_spec(norm_sref)

    if mode == "p3c_flow":
        if flow_prior is None:
            raise ValueError("P3c Flow prior is not loaded.")
        if spec.is_single:
            u = flow_prior.sample_u(spec.seed_weights[0][0], temperature=spec.temperature)
        else:
            u = flow_prior.blend_u(spec.seed_weights, temperature=spec.temperature)
    else:
        if gmm_prior is None:
            raise ValueError("P2 GMM prior is not loaded.")
        if mode == "p2_gmm_compat":
            if spec.is_single:
                u = gmm_prior.sample_u_compat(spec.seed_weights[0][0], temperature=spec.temperature)
            else:
                u = gmm_prior.blend_u_compat(spec.seed_weights, temperature=spec.temperature)
        else:
            if spec.is_single:
                u = gmm_prior.sample_u_demo(spec.seed_weights[0][0], temperature=spec.temperature)
            else:
                u = gmm_prior.blend_u_demo(spec.seed_weights, temperature=spec.temperature)

    u_t = torch.from_numpy(np.asarray(u, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        tokens = bottleneck.decode(u_t)[0].detach().cpu().float().contiguous()

    if tokens.ndim != 2 or tuple(tokens.shape) != (
        bottleneck.cfg.num_tokens,
        bottleneck.cfg.speaker_dim,
    ):
        raise RuntimeError(f"Unexpected sref decoded token shape: {tuple(tokens.shape)}")
    if not torch.isfinite(tokens).all():
        raise RuntimeError("Decoded sref speaker embedding contains NaN or Inf.")

    meta: dict[str, Any] = {
        "sref": norm_sref,
        "prior_mode": mode,
        "temperature": float(spec.temperature),
        "seed_count": len(spec.seed_weights),
        "num_tokens": int(tokens.shape[0]),
        "speaker_dim": int(tokens.shape[1]),
        "dtype": "float32",
    }
    return tokens, meta


def resolve_sref_embedding(
    sref_str: str,
    prior_mode: str = "p2_gmm_compat",
    *,
    download: bool = False,
    weights_dir: Path | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Resolve ``sref:`` using cached ``models/sref_v5`` weights into ``(32, 768)`` float32."""
    mode = _normalize_prior_mode(prior_mode)
    paths = ensure_sref_v5_weights(mode, download=download, weights_dir=weights_dir)
    bottleneck = _get_bottleneck(paths["decoder_only.pt"])
    gmm_prior = _get_gmm_prior(paths["P2_gmm.npz"]) if "P2_gmm.npz" in paths else None
    flow_prior = (
        _get_flow_prior(paths["P3c_knn_mixup_flow.pt"])
        if "P3c_knn_mixup_flow.pt" in paths
        else None
    )
    return resolve_sref_embedding_with_modules(
        sref_str,
        bottleneck=bottleneck,
        gmm_prior=gmm_prior,
        flow_prior=flow_prior,
        prior_mode=mode,
    )


def save_speaker_embedding_file(
    tokens: torch.Tensor,
    out_path: Path | str,
    *,
    sidecar_meta: dict[str, Any] | None = None,
    write_sidecar: bool = True,
) -> Path:
    """Save ``(K, C)`` float32 speaker tokens to ``.speaker.safetensors`` (+ optional sidecar)."""
    target = Path(out_path)
    if not target.name.lower().endswith(SPEAKER_EMBED_SUFFIX):
        raise ValueError(
            f"Output filename must end with {SPEAKER_EMBED_SUFFIX!r}: {target.name}"
        )
    t = tokens.detach().cpu().float().contiguous()
    if t.ndim == 3 and t.shape[0] == 1:
        t = t[0].contiguous()
    if t.ndim != 2 or int(t.shape[0]) <= 0 or int(t.shape[1]) <= 0:
        raise ValueError(f"Expected 2D speaker embedding (K, C), got {tuple(t.shape)}")
    if not torch.isfinite(t).all():
        raise ValueError("Speaker embedding contains NaN or Inf.")

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp")
    save_safetensors_file({SPEAKER_EMBEDDING_KEY: t}, str(tmp_path), metadata={})
    tmp_path.replace(target)

    if write_sidecar and sidecar_meta is not None:
        stem = target.name[: -len(SPEAKER_EMBED_SUFFIX)]
        sidecar_path = target.with_name(f"{stem}.speaker.meta.json")
        meta_payload = {
            "model_generation": "v5",
            "source": "sref_pytorch",
            "num_tokens": int(t.shape[0]),
            "speaker_dim": int(t.shape[1]),
            "dtype": "float32",
            **sidecar_meta,
        }
        tmp_meta = sidecar_path.with_name(f".{sidecar_path.name}.tmp")
        tmp_meta.write_text(
            json.dumps(meta_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp_meta.replace(sidecar_path)

    return target


def export_sref_speaker_safetensors(
    sref_str: str,
    out_path: Path | str,
    *,
    prior_mode: str = "p2_gmm_compat",
    download: bool = False,
    write_sidecar: bool = True,
    weights_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate and save a `.speaker.safetensors` file directly from an `sref:` string (CPU only)."""
    tokens, meta = resolve_sref_embedding(
        sref_str,
        prior_mode=prior_mode,
        download=download,
        weights_dir=weights_dir,
    )
    saved_path = save_speaker_embedding_file(
        tokens,
        out_path,
        sidecar_meta=meta,
        write_sidecar=write_sidecar,
    )
    return {
        "path": str(saved_path),
        "filename": saved_path.name,
        "size_bytes": int(saved_path.stat().st_size),
        **meta,
    }
