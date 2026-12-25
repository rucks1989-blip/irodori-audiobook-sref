from __future__ import annotations

import math
import re
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from .config import load_config, resolve_app_path

EngineSrefId = Literal["v4.1-sref", "v5-sref", "v5-pytorch"]
GenderId = Literal["male", "female", "unknown"]

DEFAULT_GACHA_TEMPERATURE = 1.25
MIN_GACHA_TEMPERATURE = 1.00
MAX_GACHA_TEMPERATURE = 1.45
CONTRAST_MAX_TEMPERATURE = 1.10
CONTRAST_WEIGHT_A_CHOICES = (1.25, 1.30, 1.35)
MAX_SREF_BLEND_SEEDS = 64

_TWO_PI = 6.283185307179586
_INV_2_53 = 2.0 ** -53
_MASK64 = (1 << 64) - 1
_F32_MAX = float(np.finfo(np.float32).max)

# Empirical median F0 (Hz, 16kHz pYIN) measured across bands 0..3 (4 seeds/band per model):
#   v4.1-sref: band 0=167.9 (YIN 136.8), band 1=207.1 (YIN 201.9), band 2=256.5 (YIN 240.5), band 3=403.5 (YIN 381.4)
#   v5-sref:   band 0=167.2 (YIN 149.9), band 1=241.9 (YIN 233.9), band 2=246.4 (YIN 239.5), band 3=336.9 (YIN 321.7)
MEASURED_BAND_F0_HZ: dict[str, dict[int, float | None]] = {
    "v4.1-sref": {0: 167.9, 1: 207.1, 2: 256.5, 3: 403.5},
    "v5-sref": {0: 167.2, 1: 241.9, 2: 246.4, 3: 336.9},
    "v5-pytorch": {0: 167.2, 1: 241.9, 2: 246.4, 3: 336.9},
}

GENDER_BANDS: dict[str, dict[GenderId, tuple[int, ...]]] = {
    "v4.1-sref": {
        "male": (0,),
        "female": (2, 3),
        "unknown": (0, 1, 2, 3),
    },
    "v5-sref": {
        "male": (0,),
        "female": (2, 3),
        "unknown": (0, 1, 2, 3),
    },
    "v5-pytorch": {
        "male": (0,),
        "female": (2, 3),
        "unknown": (0, 1, 2, 3),
    },
}


class MT19937_64:
    """Exact C++11 std::mt19937_64 implementation (w=64, n=312, m=156, r=31)."""

    NN = 312
    MM = 156
    MATRIX_A = 0xB5026F5AA96619E9
    UPPER_MASK = 0xFFFFFFFF80000000
    LOWER_MASK = 0x7FFFFFFF
    _MAG01 = (0, MATRIX_A)

    def __init__(self, seed: int = 5489) -> None:
        self.mt = [0] * self.NN
        s = int(seed) & _MASK64
        self.mt[0] = s
        mt = self.mt
        for i in range(1, self.NN):
            prev = mt[i - 1]
            mt[i] = (6364136223846793005 * (prev ^ (prev >> 62)) + i) & _MASK64
        self.mti = self.NN

    def _twist(self) -> None:
        mt = self.mt
        mag01 = self._MAG01
        upper = self.UPPER_MASK
        lower = self.LOWER_MASK
        nn = self.NN
        mm = self.MM
        for i in range(nn - mm):
            x = (mt[i] & upper) | (mt[i + 1] & lower)
            mt[i] = mt[i + mm] ^ (x >> 1) ^ mag01[x & 1]
        for i in range(nn - mm, nn - 1):
            x = (mt[i] & upper) | (mt[i + 1] & lower)
            mt[i] = mt[i + (mm - nn)] ^ (x >> 1) ^ mag01[x & 1]
        x = (mt[nn - 1] & upper) | (mt[0] & lower)
        mt[nn - 1] = mt[mm - 1] ^ (x >> 1) ^ mag01[x & 1]
        self.mti = 0

    def next_u64(self) -> int:
        if self.mti >= self.NN:
            self._twist()
        y = self.mt[self.mti]
        self.mti += 1
        y ^= (y >> 29) & 0x5555555555555555
        y ^= (y << 17) & 0x71D67FFFEDA60000
        y ^= (y << 37) & 0xFFF7EEE000000000
        y ^= y >> 43
        return y & _MASK64

    def next_f64_01(self) -> float:
        return (self.next_u64() >> 11) * _INV_2_53


def predict_band(seed: int, num_bands: int = 4) -> int:
    """Fast band prediction matching SrefPrior::sample_u's first MT19937_64 draw."""
    if num_bands <= 1:
        return 0
    s = int(seed) & _MASK64
    mt = [0] * 312
    mt[0] = s
    # Only mt[0], mt[1], and mt[156] are needed to compute the very first output after twist.
    for i in range(1, 157):
        prev = mt[i - 1]
        mt[i] = (6364136223846793005 * (prev ^ (prev >> 62)) + i) & _MASK64
    x = (mt[0] & 0xFFFFFFFF80000000) | (mt[1] & 0x7FFFFFFF)
    y = mt[156] ^ (x >> 1) ^ (0xB5026F5AA96619E9 if (x & 1) else 0)
    y ^= (y >> 29) & 0x5555555555555555
    y ^= (y << 17) & 0x71D67FFFEDA60000
    y ^= (y << 37) & 0xFFF7EEE000000000
    y ^= y >> 43
    y &= _MASK64
    u_band = (y >> 11) * _INV_2_53
    return min(num_bands - 1, int(u_band * num_bands))


@dataclass(frozen=True)
class SrefVoiceSpec:
    seed_weights: tuple[tuple[int, float], ...]
    temperature: float = 1.0

    @property
    def is_single(self) -> bool:
        return len(self.seed_weights) == 1


_DECIMAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _parse_u64_strict(text: str) -> int:
    if not text:
        raise ValueError("sref seed must not be empty")
    if not text.isascii() or not text.isdigit():
        raise ValueError(f'sref seed "{text}" must be a non-negative integer')
    val = int(text)
    if val > _MASK64:
        raise ValueError(f'sref seed "{text}" exceeds 64-bit unsigned integer range')
    return val


def _has_nonzero_digit(text: str) -> bool:
    for ch in text:
        if ch in ("e", "E"):
            break
        if "1" <= ch <= "9":
            return True
    return False


def _parse_decimal_strict(text: str, what: str) -> tuple[float, float]:
    if not _DECIMAL_RE.match(text):
        raise ValueError(f'sref {what} "{text}" is not a valid decimal number')
    d = float(text)
    if not math.isfinite(d) or d > _F32_MAX or d < -_F32_MAX:
        raise ValueError(f'sref {what} "{text}" is outside float32 range')
    f = 0.0 if d == 0.0 else float(np.float32(d))
    if _has_nonzero_digit(text) and (d == 0.0 or f == 0.0):
        raise ValueError(f'sref {what} "{text}" underflows float32')
    return d, f


def _validate_blend_weights(seed_weights: Sequence[tuple[int, float]]) -> float:
    if not seed_weights:
        raise ValueError("sref blend requires at least one seed:weight pair")
    if len(seed_weights) > MAX_SREF_BLEND_SEEDS:
        raise ValueError(f"sref blend takes at most {MAX_SREF_BLEND_SEEDS} seeds")
    w_sum = 0.0
    abs_sum = 0.0
    for _, w in seed_weights:
        if not math.isfinite(w):
            raise ValueError("sref blend weight must be finite")
        w_sum += float(w)
        abs_sum += abs(float(w))
    if not math.isfinite(w_sum) or not math.isfinite(abs_sum) or abs_sum <= 0.0 or abs(w_sum) <= 1e-6 * abs_sum:
        raise ValueError("sum of sref blend weights is zero or ill-conditioned")
    return w_sum


def parse_sref_spec(voice: str) -> SrefVoiceSpec:
    """Matches irodori::parse_sref_spec in vendor/speech.cpp/src/families/irodori-tts/sref.cpp."""
    raw = str(voice or "").strip()
    if not raw.startswith("sref:"):
        raise ValueError('dynamic sref voice must start with "sref:"')
    rest = raw[5:]
    if not rest:
        raise ValueError(f'sref voice "{raw}" is missing a seed')

    q_pos = rest.find("?")
    body = rest if q_pos == -1 else rest[:q_pos]
    if not body:
        raise ValueError(f'sref voice "{raw}" is missing a seed')

    temperature = 1.0
    if q_pos != -1:
        query = rest[q_pos + 1 :]
        if not query or "?" in query:
            raise ValueError(f'sref voice "{raw}" has an invalid query string')
        has_temp = False
        for param in query.split("&"):
            eq = param.find("=")
            if not param or eq <= 0 or eq + 1 == len(param):
                raise ValueError(f'sref query parameter "{param}" must be key=value')
            key = param[:eq]
            val = param[eq + 1 :]
            if key not in ("t", "temperature"):
                raise ValueError(f'unknown sref parameter "{key}"; supported parameter is t')
            if has_temp:
                raise ValueError("duplicate sref temperature parameter")
            has_temp = True
            temp_d, temp_f = _parse_decimal_strict(val, "temperature")
            if temp_d < 0.0 or math.copysign(1.0, temp_d) < 0.0:
                raise ValueError("sref temperature must be non-negative")
            temperature = temp_f

    items = body.split(",")
    raw_pairs: list[tuple[int, float]] = []
    for item in items:
        if not item:
            raise ValueError(f'sref voice "{raw}" has an empty seed entry')
        if len(raw_pairs) >= MAX_SREF_BLEND_SEEDS:
            raise ValueError(f"sref blend takes at most {MAX_SREF_BLEND_SEEDS} seeds")
        colon = item.find(":")
        if colon == -1:
            seed = _parse_u64_strict(item)
            weight = 1.0
        else:
            if ":" in item[colon + 1 :]:
                raise ValueError(f'sref blend entry "{item}" must be seed or seed:weight')
            seed = _parse_u64_strict(item[:colon])
            _, weight = _parse_decimal_strict(item[colon + 1 :], "blend weight")
        raw_pairs.append((seed, weight))

    w_sum = _validate_blend_weights(raw_pairs)
    if len(raw_pairs) == 1:
        norm_pairs = ((raw_pairs[0][0], 1.0),)
    else:
        norm_pairs = tuple(
            (s, 0.0 if float(np.float32(float(w) / w_sum)) == 0.0 else float(np.float32(float(w) / w_sum)))
            for s, w in raw_pairs
        )
    return SrefVoiceSpec(seed_weights=norm_pairs, temperature=temperature)


def normalize_sref_str(raw: str) -> str:
    trimmed = str(raw or "").strip()
    if not trimmed:
        return ""
    if trimmed.lower().startswith("sref:"):
        return f"sref:{trimmed[5:].strip()}"
    return f"sref:{trimmed}"


def clamp_gacha_temperature(val: Any) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return DEFAULT_GACHA_TEMPERATURE
    if not math.isfinite(num):
        return DEFAULT_GACHA_TEMPERATURE
    return round(max(MIN_GACHA_TEMPERATURE, min(MAX_GACHA_TEMPERATURE, num)), 2)


def clamp_contrast_temperature(val: Any) -> float:
    return min(clamp_gacha_temperature(val), CONTRAST_MAX_TEMPERATURE)


def format_sref(seed: int, temperature: float = DEFAULT_GACHA_TEMPERATURE) -> str:
    s = int(seed)
    t = float(temperature)
    if abs(t - 1.0) < 1e-4:
        return f"sref:{s}"
    return f"sref:{s}?t={t:.2f}"


def format_contrast_sref(
    seed_a: int,
    w_a: float,
    seed_b: int,
    w_b: float,
    temperature: float = CONTRAST_MAX_TEMPERATURE,
) -> str:
    body = f"{int(seed_a)}:{float(w_a):.2f},{int(seed_b)}:{float(w_b):.2f}"
    t = float(temperature)
    if abs(t - 1.0) < 1e-4:
        return f"sref:{body}"
    return f"sref:{body}?t={t:.2f}"


# ---------- Pure-Python GGUF v2/v3 Prior Reader ----------

_GGUF_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("B", 1),
    1: ("b", 1),
    2: ("H", 2),
    3: ("h", 2),
    4: ("I", 4),
    5: ("i", 4),
    6: ("f", 4),
    7: ("?", 1),
    10: ("Q", 8),
    11: ("q", 8),
    12: ("d", 8),
}


def _gguf_read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _gguf_read_val(f, val_type: int) -> Any:
    if val_type == 8:
        return _gguf_read_str(f)
    if val_type == 9:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        return [_gguf_read_val(f, elem_type) for _ in range(count)]
    fmt_info = _GGUF_SCALAR_FORMATS.get(val_type)
    if fmt_info is None:
        raise ValueError(f"Unsupported GGUF metadata type: {val_type}")
    fmt, sz = fmt_info
    return struct.unpack("<" + fmt, f.read(sz))[0]


def _read_gguf_f32_tensor(f, data_offset: int, dims: tuple[int, ...], ttype: int, offset: int) -> np.ndarray:
    count = 1
    for d in dims:
        count *= int(d)
    f.seek(data_offset + int(offset))
    shape = tuple(reversed(dims))
    if ttype == 0:  # GGML_TYPE_F32
        arr = np.frombuffer(f.read(count * 4), dtype="<f4").copy()
    elif ttype == 1:  # GGML_TYPE_F16
        arr = np.frombuffer(f.read(count * 2), dtype="<f2").astype(np.float32)
    else:
        raise ValueError(f"Unsupported GGML tensor type for sref prior: {ttype}")
    if arr.size != count:
        raise EOFError("Unexpected EOF reading GGUF sref prior tensor")
    return arr.reshape(shape)


def _load_gguf_sref_tensors(gguf_path: Path) -> tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]:
    with gguf_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF file (bad magic): {gguf_path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver}: {gguf_path}")

        alignment = 32
        meta: dict[str, Any] = {}
        wanted_kv = {
            "general.alignment",
            "irodori-tts.sref.latent_dim",
            "irodori-tts.sref.gmm.num_bands",
            "irodori-tts.sref.gmm.num_components",
        }
        for _ in range(n_kv):
            k = _gguf_read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            v = _gguf_read_val(f, vt)
            if k in wanted_kv:
                meta[k] = v

        alignment = int(meta.get("general.alignment") or 32)
        wanted_tensors = {
            "sref.prior.gmm.weights",
            "sref.prior.gmm.means",
            "sref.prior.gmm.stds",
        }
        tensor_info: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(n_tensors):
            name = _gguf_read_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            if name in wanted_tensors:
                tensor_info[name] = (tuple(int(d) for d in dims), int(ttype), int(offset))

        missing = wanted_tensors - set(tensor_info.keys())
        if missing:
            raise ValueError(f"GGUF is missing sref prior tensors {sorted(missing)}: {gguf_path}")

        pos = f.tell()
        data_offset = ((pos + alignment - 1) // alignment) * alignment

        weights = _read_gguf_f32_tensor(f, data_offset, *tensor_info["sref.prior.gmm.weights"])
        means = _read_gguf_f32_tensor(f, data_offset, *tensor_info["sref.prior.gmm.means"])
        stds = _read_gguf_f32_tensor(f, data_offset, *tensor_info["sref.prior.gmm.stds"])

    latent_dim = int(meta.get("irodori-tts.sref.latent_dim") or means.shape[-1])
    num_bands = int(meta.get("irodori-tts.sref.gmm.num_bands") or weights.shape[0])
    num_components = int(meta.get("irodori-tts.sref.gmm.num_components") or weights.shape[1])

    return latent_dim, num_bands, num_components, weights, means, stds


class SrefPrior:
    """CPU Python mirror of irodori::SrefPrior loaded directly from a GGUF file."""

    def __init__(
        self,
        latent_dim: int,
        num_bands: int,
        num_components: int,
        weights: np.ndarray,
        means: np.ndarray,
        stds: np.ndarray,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.num_bands = int(num_bands)
        self.num_components = int(num_components)

        w = np.asarray(weights, dtype=np.float32).reshape((self.num_bands, self.num_components)).copy()
        m = np.asarray(means, dtype=np.float32).reshape((self.num_bands, self.num_components, self.latent_dim)).copy()
        s = np.asarray(stds, dtype=np.float32).reshape((self.num_bands, self.num_components, self.latent_dim)).copy()

        if np.any(s < 0.0) or not (np.all(np.isfinite(w)) and np.all(np.isfinite(m)) and np.all(np.isfinite(s))):
            raise ValueError("Invalid sref prior GMM tensor values")

        for b in range(self.num_bands):
            row_sum = float(np.sum(w[b], dtype=np.float64))
            if row_sum <= 0.0 or np.any(w[b] < 0.0):
                raise ValueError(f"Invalid weights in sref prior band {b}")
            for c in range(self.num_components):
                w[b, c] = np.float32(float(w[b, c]) / row_sum)

        self.weights = w
        self.means = m
        self.stds = s

    @classmethod
    def from_gguf(cls, gguf_path: Path) -> SrefPrior:
        ld, nb, nc, w, m, s = _load_gguf_sref_tensors(gguf_path)
        return cls(ld, nb, nc, w, m, s)

    def sample_u_with_info(self, seed: int, temperature: float = 1.0) -> tuple[np.ndarray, int, int]:
        temp_f = float(np.float32(temperature))
        if not math.isfinite(temp_f) or temp_f < 0.0:
            raise ValueError("sref temperature must be finite and non-negative")

        rng = MT19937_64(seed)
        u_band = rng.next_f64_01()
        band = min(self.num_bands - 1, int(u_band * self.num_bands))

        u_comp = rng.next_f64_01()
        comp = self.num_components - 1
        last_positive = 0
        cdf = 0.0
        for c in range(self.num_components):
            w = float(self.weights[band, c])
            if w > 0.0:
                last_positive = c
            cdf += w
            if u_comp < cdf and w > 0.0:
                comp = c
                break
            if c == self.num_components - 1:
                comp = last_positive

        mean = self.means[band, comp]
        sd = self.stds[band, comp]
        out = np.empty((self.latent_dim,), dtype=np.float32)

        temp_d = float(temp_f)
        for d in range(0, self.latent_dim, 2):
            u1 = ((rng.next_u64() >> 11) + 1.0) * _INV_2_53
            u2 = (rng.next_u64() >> 11) * _INV_2_53
            r = math.sqrt(-2.0 * math.log(u1))
            z0 = r * math.cos(_TWO_PI * u2)
            v0 = float(np.float32(float(mean[d]) + temp_d * z0 * float(sd[d])))
            if not math.isfinite(v0):
                raise OverflowError("sref sample overflowed for this temperature")
            out[d] = v0
            if d + 1 < self.latent_dim:
                z1 = r * math.sin(_TWO_PI * u2)
                v1 = float(np.float32(float(mean[d + 1]) + temp_d * z1 * float(sd[d + 1])))
                if not math.isfinite(v1):
                    raise OverflowError("sref sample overflowed for this temperature")
                out[d + 1] = v1

        return out, band, comp

    def sample_u(self, seed: int, temperature: float = 1.0) -> np.ndarray:
        u, _, _ = self.sample_u_with_info(seed, temperature)
        return u

    def blend_u(self, seed_weights: Sequence[tuple[int, float]], temperature: float = 1.0) -> np.ndarray:
        w_sum = _validate_blend_weights(seed_weights)
        acc = np.zeros((self.latent_dim,), dtype=np.float64)
        for seed, w in seed_weights:
            norm_w = float(np.float32(w)) / w_sum
            u = self.sample_u(seed, temperature).astype(np.float64)
            acc += norm_w * u
        out = acc.astype(np.float32)
        if not np.all(np.isfinite(out)):
            raise OverflowError("sref blend overflowed for these weights")
        return out

    def sample_spec(self, sref_str: str) -> np.ndarray:
        spec = parse_sref_spec(normalize_sref_str(sref_str))
        if spec.is_single:
            return self.sample_u(spec.seed_weights[0][0], spec.temperature)
        return self.blend_u(spec.seed_weights, spec.temperature)


_PRIOR_CACHE_LOCK = threading.Lock()
_PRIOR_CACHE: dict[tuple[str, int, int], SrefPrior] = {}


def load_sref_prior(gguf_path: Path) -> SrefPrior:
    resolved = gguf_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"GGUF model not found: {resolved}")
    st = resolved.stat()
    key = (str(resolved), st.st_mtime_ns, st.st_size)
    with _PRIOR_CACHE_LOCK:
        cached = _PRIOR_CACHE.get(key)
        if cached is not None:
            return cached
        prior = SrefPrior.from_gguf(resolved)
        _PRIOR_CACHE[key] = prior
        return prior


def resolve_gguf_path_for_engine(engine: str) -> Path:
    cfg = load_config()
    if engine in ("v5-sref", "v5-pytorch"):
        return resolve_app_path(cfg.v5_sref.gguf_path)
    if engine == "v4.1-sref":
        return resolve_app_path(cfg.sref.gguf_path)
    raise ValueError(f"SrefPrior is only supported for v4.1-sref / v5-sref / v5-pytorch (got {engine!r})")


def get_sref_prior_for_engine(engine: str) -> SrefPrior:
    if engine == "v5-pytorch":
        from .config import SREF_V5_WEIGHTS_DIR

        npz_path = SREF_V5_WEIGHTS_DIR / "P2_gmm.npz"
        if npz_path.is_file():
            resolved = npz_path.resolve()
            st = resolved.stat()
            key = (str(resolved), st.st_mtime_ns, st.st_size)
            with _PRIOR_CACHE_LOCK:
                cached = _PRIOR_CACHE.get(key)
                if cached is not None:
                    return cached
                with np.load(resolved, allow_pickle=False) as d:
                    nb = int(d["num_bands"])
                    weights = np.stack([d[f"weights_{b}"] for b in range(nb)], axis=0)
                    means = np.stack([d[f"means_{b}"] for b in range(nb)], axis=0)
                    stds = np.stack([d[f"stds_{b}"] for b in range(nb)], axis=0)
                prior = SrefPrior(
                    latent_dim=int(means.shape[-1]),
                    num_bands=nb,
                    num_components=int(weights.shape[1]),
                    weights=weights,
                    means=means,
                    stds=stds,
                )
                _PRIOR_CACHE[key] = prior
                return prior
    return load_sref_prior(resolve_gguf_path_for_engine(engine))


def get_allowed_bands(engine: str, gender: str) -> tuple[int, ...]:
    eng_map = GENDER_BANDS.get(engine) or GENDER_BANDS["v4.1-sref"]
    g = gender if gender in ("male", "female", "unknown") else "unknown"
    return eng_map[g]


def _collect_reference_latents(
    prior: SrefPrior,
    srefs: Sequence[str],
) -> tuple[np.ndarray, set[int]]:
    vecs: list[np.ndarray] = []
    banned_seeds: set[int] = set()
    for raw in srefs:
        norm = normalize_sref_str(raw)
        if not norm:
            continue
        try:
            spec = parse_sref_spec(norm)
            for s, _ in spec.seed_weights:
                banned_seeds.add(int(s))
            u = (
                prior.sample_u(spec.seed_weights[0][0], spec.temperature)
                if spec.is_single
                else prior.blend_u(spec.seed_weights, spec.temperature)
            )
            vecs.append(u)
        except Exception:
            continue
    if not vecs:
        return np.zeros((0, prior.latent_dim), dtype=np.float32), banned_seeds
    return np.stack(vecs, axis=0), banned_seeds


def _gather_band_candidates(
    allowed_bands: tuple[int, ...],
    num_bands: int,
    banned_seeds: set[int],
    pool_size: int,
    rng: np.random.Generator,
    seed_min: int = 1,
    seed_max: int = 9_999_999,
) -> list[int]:
    allowed_set = set(int(b) for b in allowed_bands)
    picked: list[int] = []
    seen: set[int] = set(banned_seeds)
    max_attempts = max(pool_size * 24, 4096)
    attempts = 0
    while len(picked) < pool_size and attempts < max_attempts:
        batch_n = min(pool_size * 4, max_attempts - attempts)
        raw_seeds = rng.integers(seed_min, seed_max + 1, size=batch_n, dtype=np.int64)
        attempts += batch_n
        for raw_s in raw_seeds.tolist():
            if raw_s in seen:
                continue
            if predict_band(raw_s, num_bands=num_bands) in allowed_set:
                seen.add(raw_s)
                picked.append(int(raw_s))
                if len(picked) >= pool_size:
                    break
    return picked


def _select_farthest_candidate(
    prior: SrefPrior,
    candidates: list[int],
    ref_U: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
) -> tuple[int, np.ndarray, int, float | None]:
    if not candidates:
        raise RuntimeError("No candidate seeds found for the requested band.")

    if ref_U.shape[0] == 0:
        idx = int(rng.integers(0, len(candidates)))
        chosen_seed = candidates[idx]
        chosen_u, band, _ = prior.sample_u_with_info(chosen_seed, temperature)
        return chosen_seed, chosen_u, band, None

    cand_U = np.stack([prior.sample_u(s, temperature) for s in candidates], axis=0)
    # Squared Euclidean distance matrix: (K, M)
    diff = cand_U[:, None, :] - ref_U[None, :, :]
    sq_dists = np.sum(diff * diff, axis=2)
    min_sq_dists = np.min(sq_dists, axis=1)
    best_idx = int(np.argmax(min_sq_dists))
    best_seed = candidates[best_idx]
    best_u = cand_U[best_idx]
    band = predict_band(best_seed, num_bands=prior.num_bands)
    min_dist = round(float(math.sqrt(max(0.0, float(min_sq_dists[best_idx])))), 4)
    return best_seed, best_u, band, min_dist


def pick_diverse_sref(
    *,
    engine: str,
    gender: str = "unknown",
    temperature: float = DEFAULT_GACHA_TEMPERATURE,
    existing_srefs: Sequence[str] = (),
    exclude_srefs: Sequence[str] = (),
    candidate_pool: int = 384,
    rng_seed: int | None = None,
) -> dict[str, Any]:
    prior = get_sref_prior_for_engine(engine)
    temp = clamp_gacha_temperature(temperature)
    allowed_bands = get_allowed_bands(engine, gender)
    ref_U, banned_seeds = _collect_reference_latents(prior, [*existing_srefs, *exclude_srefs])
    rng = np.random.default_rng(rng_seed)

    candidates = _gather_band_candidates(
        allowed_bands=allowed_bands,
        num_bands=prior.num_bands,
        banned_seeds=banned_seeds,
        pool_size=max(32, int(candidate_pool)),
        rng=rng,
    )
    seed, _, band, min_dist = _select_farthest_candidate(prior, candidates, ref_U, temp, rng)
    return {
        "engine": engine,
        "gender": gender if gender in ("male", "female", "unknown") else "unknown",
        "mode": "standard",
        "seed": seed,
        "sref": format_sref(seed, temp),
        "band": band,
        "temperature": temp,
        "min_distance": min_dist,
    }


def pick_diverse_contrast_sref(
    *,
    engine: str,
    gender: str = "unknown",
    temperature: float = DEFAULT_GACHA_TEMPERATURE,
    existing_srefs: Sequence[str] = (),
    exclude_srefs: Sequence[str] = (),
    candidate_pool: int = 192,
    rng_seed: int | None = None,
) -> dict[str, Any]:
    """Pick a same-band subtraction blend (seed_a:w_a, seed_b:w_b) maximizing 64D distance."""
    prior = get_sref_prior_for_engine(engine)
    temp = clamp_contrast_temperature(temperature)
    norm_gender = gender if gender in ("male", "female", "unknown") else "unknown"
    allowed_bands = get_allowed_bands(engine, norm_gender)
    all_refs = [*existing_srefs, *exclude_srefs]
    ref_U, banned_seeds = _collect_reference_latents(prior, all_refs)
    banned_srefs = {normalize_sref_str(s) for s in all_refs if normalize_sref_str(s)}
    rng = np.random.default_rng(rng_seed)

    pool_target = max(32, int(candidate_pool))
    per_band_target = max(32, math.ceil(pool_target / max(1, len(allowed_bands))) + 16)
    band_seeds: dict[int, list[int]] = {}
    for b in allowed_bands:
        seeds_b = _gather_band_candidates(
            allowed_bands=(b,),
            num_bands=prior.num_bands,
            banned_seeds=banned_seeds,
            pool_size=per_band_target,
            rng=rng,
        )
        if len(seeds_b) >= 2:
            band_seeds[b] = seeds_b

    if not band_seeds:
        raise RuntimeError("No candidate seed pairs found for the requested band.")

    valid_bands = list(band_seeds.keys())
    candidates: list[tuple[int, int, int, float, float, str, np.ndarray]] = []
    seen_pairs: set[tuple[int, int]] = set()
    max_pair_attempts = pool_target * 6
    attempts = 0
    while len(candidates) < pool_target and attempts < max_pair_attempts:
        attempts += 1
        b = valid_bands[int(rng.integers(0, len(valid_bands)))]
        sb_list = band_seeds[b]
        idx_a = int(rng.integers(0, len(sb_list)))
        idx_b = int(rng.integers(0, len(sb_list) - 1))
        if idx_b >= idx_a:
            idx_b += 1
        seed_a = sb_list[idx_a]
        seed_b = sb_list[idx_b]
        if seed_a == seed_b or (seed_a, seed_b) in seen_pairs:
            continue
        seen_pairs.add((seed_a, seed_b))

        w_a = float(CONTRAST_WEIGHT_A_CHOICES[int(rng.integers(0, len(CONTRAST_WEIGHT_A_CHOICES)))])
        w_b = round(1.0 - w_a, 2)
        sref_str = format_contrast_sref(seed_a, w_a, seed_b, w_b, temp)
        if sref_str in banned_srefs:
            continue
        u = prior.sample_spec(sref_str)
        candidates.append((seed_a, seed_b, b, w_a, w_b, sref_str, u))

    if not candidates:
        raise RuntimeError("Failed to generate contrast sref candidates.")

    if ref_U.shape[0] == 0:
        chosen = candidates[int(rng.integers(0, len(candidates)))]
        min_dist: float | None = None
    else:
        cand_U = np.stack([c[6] for c in candidates], axis=0)
        diff = cand_U[:, None, :] - ref_U[None, :, :]
        sq_dists = np.sum(diff * diff, axis=2)
        min_sq_dists = np.min(sq_dists, axis=1)
        best_idx = int(np.argmax(min_sq_dists))
        chosen = candidates[best_idx]
        min_dist = round(float(math.sqrt(max(0.0, float(min_sq_dists[best_idx])))), 4)

    seed_a, seed_b, chosen_band, w_a, w_b, sref_str, _ = chosen
    return {
        "engine": engine,
        "gender": norm_gender,
        "mode": "contrast",
        "seed": seed_a,
        "seed_a": seed_a,
        "seed_b": seed_b,
        "weight_a": w_a,
        "weight_b": w_b,
        "sref": sref_str,
        "band": chosen_band,
        "temperature": temp,
        "min_distance": min_dist,
    }


def pick_diverse_srefs_bulk(
    *,
    engine: str,
    targets: Sequence[dict[str, Any]],
    temperature: float = DEFAULT_GACHA_TEMPERATURE,
    existing_srefs: Sequence[str] = (),
    candidate_pool: int = 256,
    rng_seed: int | None = None,
) -> dict[str, dict[str, Any]]:
    prior = get_sref_prior_for_engine(engine)
    temp = clamp_gacha_temperature(temperature)
    ref_U, banned_seeds = _collect_reference_latents(prior, existing_srefs)
    rng = np.random.default_rng(rng_seed)

    assignments: dict[str, dict[str, Any]] = {}
    pool_size = max(32, int(candidate_pool))

    for tgt in targets:
        cid = str(tgt.get("character_id") or "").strip()
        if not cid:
            continue
        gender = str(tgt.get("gender") or "unknown").strip()
        if gender not in ("male", "female", "unknown"):
            gender = "unknown"
        allowed_bands = get_allowed_bands(engine, gender)
        candidates = _gather_band_candidates(
            allowed_bands=allowed_bands,
            num_bands=prior.num_bands,
            banned_seeds=banned_seeds,
            pool_size=pool_size,
            rng=rng,
        )
        seed, u, band, min_dist = _select_farthest_candidate(prior, candidates, ref_U, temp, rng)
        banned_seeds.add(seed)
        ref_U = u[None, :] if ref_U.shape[0] == 0 else np.vstack([ref_U, u[None, :]])
        assignments[cid] = {
            "seed": seed,
            "sref": format_sref(seed, temp),
            "band": band,
            "gender": gender,
            "temperature": temp,
            "min_distance": min_dist,
        }

    return assignments


def inspect_sref_latent(
    sref_str: str,
    *,
    engine: str = "v5-sref",
) -> dict[str, Any]:
    """Inspect a parsed sref spec's 64D latent norm, band proximity, and F0 axis projection."""
    norm = normalize_sref_str(sref_str)
    if not norm:
        raise ValueError("sref 文字列が空です。")
    spec = parse_sref_spec(norm)
    prior = get_sref_prior_for_engine(engine)
    u = prior.sample_spec(norm).astype(np.float64)

    latent_norm = round(float(np.linalg.norm(u)), 4)
    if latent_norm <= 4.8:
        norm_status = "ok"
    elif latent_norm <= 6.0:
        norm_status = "strong"
    else:
        norm_status = "high"

    centroids = np.stack(
        [
            np.sum(prior.weights[b, :, None].astype(np.float64) * prior.means[b].astype(np.float64), axis=0)
            for b in range(prior.num_bands)
        ],
        axis=0,
    )
    dists = np.linalg.norm(centroids - u[None, :], axis=1)
    nearest_band = int(np.argmin(dists))

    if prior.num_bands >= 2:
        axis = centroids[-1] - centroids[0]
        denom = float(np.dot(axis, axis))
        f0_proj = round(float(np.dot(u - centroids[0], axis) / denom), 3) if denom > 1e-12 else 0.0
    else:
        f0_proj = 0.0

    base_seed = int(spec.seed_weights[0][0])
    base_band = predict_band(base_seed, prior.num_bands)
    f0_map = MEASURED_BAND_F0_HZ.get(engine, {})

    return {
        "engine": engine,
        "sref": norm,
        "seed_count": len(spec.seed_weights),
        "temperature": round(float(spec.temperature), 4),
        "base_seed": base_seed,
        "base_band": base_band,
        "base_band_f0_hz": f0_map.get(base_band),
        "nearest_band": nearest_band,
        "nearest_band_f0_hz": f0_map.get(nearest_band),
        "f0_projection": f0_proj,
        "latent_norm": latent_norm,
        "norm_status": norm_status,
    }


def pick_band_sref_seed(
    *,
    engine: str = "v5-sref",
    band: int | None = None,
    temperature: float = 1.0,
    exclude_seeds: Sequence[int] = (),
    candidate_pool: int = 256,
    rng_seed: int | None = None,
) -> dict[str, Any]:
    """Pick a random sref seed within an explicit F0 band (0..num_bands-1) or all bands."""
    prior = get_sref_prior_for_engine(engine)
    if band is not None:
        band_int = int(band)
        if band_int < 0 or band_int >= prior.num_bands:
            raise ValueError(f"band は 0..{prior.num_bands - 1} の範囲で指定してください（指定値: {band}）。")
        allowed_bands: tuple[int, ...] = (band_int,)
    else:
        allowed_bands = tuple(range(prior.num_bands))

    try:
        temp_raw = float(temperature)
    except (TypeError, ValueError):
        temp_raw = 1.0
    if not math.isfinite(temp_raw):
        temp_raw = 1.0
    temp = round(max(0.2, min(1.6, temp_raw)), 2)

    valid_excludes = [int(s) for s in exclude_seeds if int(s) >= 0]
    banned_seeds = set(valid_excludes)
    rng = np.random.default_rng(rng_seed)

    candidates = _gather_band_candidates(
        allowed_bands=allowed_bands,
        num_bands=prior.num_bands,
        banned_seeds=banned_seeds,
        pool_size=max(32, int(candidate_pool)),
        rng=rng,
    )
    if valid_excludes:
        ref_U = np.stack([prior.sample_u(s, temp) for s in valid_excludes[-32:]], axis=0)
    else:
        ref_U = np.zeros((0, prior.latent_dim), dtype=np.float32)

    seed, _, chosen_band, min_dist = _select_farthest_candidate(prior, candidates, ref_U, temp, rng)
    f0_map = MEASURED_BAND_F0_HZ.get(engine, {})
    return {
        "engine": engine,
        "seed": seed,
        "band": chosen_band,
        "band_f0_hz": f0_map.get(chosen_band),
        "temperature": temp,
        "sref": format_sref(seed, temp),
        "min_distance": min_dist,
    }
