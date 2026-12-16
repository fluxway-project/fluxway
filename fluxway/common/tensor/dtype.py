"""Canonical tensor data type and DLPack metadata registry (SSOT)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import ml_dtypes
import numpy as np


class DLDataTypeCode(IntEnum):
    """Standard DLPack C-ABI DLDataTypeCode constants (DLPack v1.0/v1.2)."""

    INT = 0
    UINT = 1
    FLOAT = 2
    OPAQUE_HANDLE = 3
    BFLOAT = 4
    COMPLEX = 5
    BOOL = 6
    FLOAT8_E3M4 = 7
    FLOAT8_E4M3 = 8
    FLOAT8_E4M3B11FNUZ = 9
    FLOAT8_E4M3FN = 10
    FLOAT8_E4M3FNUZ = 11
    FLOAT8_E5M2 = 12
    FLOAT8_E5M2FNUZ = 13
    FLOAT8_E8M0FNU = 14
    FLOAT6_E2M3FN = 15
    FLOAT6_E3M2FN = 16
    FLOAT4_E2M1FN = 17


class DLDeviceType(IntEnum):
    """Standard DLPack C-ABI DLDeviceType constants."""

    CPU = 1
    CUDA = 2
    CUDA_HOST = 3
    ROCM = 10
    ROCM_HOST = 11
    CUDA_MANAGED = 13


def is_gpu_device_type(device_type: int) -> bool:
    return device_type in (
        DLDeviceType.CUDA,
        DLDeviceType.ROCM,
        DLDeviceType.CUDA_MANAGED,
    )


class PayloadDType(IntEnum):
    """Stable transport wire codes for DLPack-compatible tensor element types."""

    INT32 = 1
    INT64 = 2
    UINT32 = 3
    UINT64 = 4
    FLOAT16 = 5
    FLOAT32 = 6
    FLOAT64 = 7
    BFLOAT16 = 8
    BOOL = 9
    INT8 = 10
    INT16 = 11
    UINT8 = 12
    UINT16 = 13
    COMPLEX64 = 14
    COMPLEX128 = 15
    FLOAT8_E4M3FN = 16
    FLOAT8_E5M2 = 17
    FLOAT8_E4M3FNUZ = 18
    FLOAT8_E5M2FNUZ = 19
    FLOAT8_E4M3B11FNUZ = 20
    FLOAT8_E3M4 = 21
    FLOAT8_E4M3 = 22
    FLOAT8_E8M0FNU = 23


@dataclass(frozen=True, slots=True)
class DTypeSpec:
    """Declarative specification for one byte-aligned scalar tensor dtype."""

    name: str
    wire_code: PayloadDType
    dl_code: DLDataTypeCode
    bits: int
    numpy_dtype: np.dtype[Any]
    torch_attr: str | None
    numpy_native_dlpack: bool
    torch_native_dlpack: bool
    numba_supported: bool
    safetensors_native: bool
    lanes: int = 1
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.lanes != 1:
            raise ValueError(f"DTypeSpec requires lanes=1, got {self.lanes}.")
        if self.bits <= 0 or self.bits % 8 != 0:
            raise ValueError(
                f"DTypeSpec {self.name!r} requires byte-aligned bits, got {self.bits}."
            )
        if not self.numpy_dtype.isnative:
            raise ValueError(
                f"DTypeSpec {self.name!r} requires native byteorder numpy_dtype."
            )
        if self.numpy_dtype.itemsize * 8 != self.bits:
            raise ValueError(
                f"DTypeSpec {self.name!r} itemsize={self.numpy_dtype.itemsize} "
                f"disagrees with bits={self.bits}."
            )

    @property
    def itemsize(self) -> int:
        return self.bits // 8

    @property
    def dl_triple(self) -> tuple[int, int, int]:
        return (int(self.dl_code), self.bits, self.lanes)

    @property
    def is_bool(self) -> bool:
        return self.dl_code is DLDataTypeCode.BOOL

    @property
    def is_signed_int(self) -> bool:
        return self.dl_code is DLDataTypeCode.INT

    @property
    def is_unsigned_int(self) -> bool:
        return self.dl_code is DLDataTypeCode.UINT

    @property
    def is_integer(self) -> bool:
        return self.is_signed_int or self.is_unsigned_int

    @property
    def is_complex(self) -> bool:
        return self.dl_code is DLDataTypeCode.COMPLEX

    @property
    def is_float(self) -> bool:
        return (
            not self.is_bool
            and not self.is_integer
            and not self.is_complex
            and self.dl_code is not DLDataTypeCode.OPAQUE_HANDLE
        )


def _is_torch_dtype(value: Any) -> bool:
    cls = type(value)
    return cls.__name__ == "dtype" and cls.__module__.split(".", 1)[0] == "torch"


class _DTypeRegistryImpl:
    """O(1) table-driven registry mapping all framework dtypes via DLPack SSOT."""

    def __init__(self) -> None:
        self._by_wire_code: dict[int, DTypeSpec] = {}
        self._by_dl_triple: dict[tuple[int, int, int], DTypeSpec] = {}
        self._by_numpy_dtype: dict[np.dtype[Any], DTypeSpec] = {}
        self._by_name: dict[str, DTypeSpec] = {}
        self._resolve_cache: dict[Any, DTypeSpec] = {}

    def register(self, spec: DTypeSpec) -> None:
        wire_key = int(spec.wire_code)
        if wire_key in self._by_wire_code:
            raise ValueError(f"Duplicate PayloadDType wire_code={wire_key}.")
        if spec.dl_triple in self._by_dl_triple:
            raise ValueError(f"Duplicate DLPack triple={spec.dl_triple}.")
        if spec.numpy_dtype in self._by_numpy_dtype:
            raise ValueError(f"Duplicate numpy_dtype={spec.numpy_dtype}.")
        all_names = (spec.name, *spec.aliases)
        for name in all_names:
            if name in self._by_name:
                raise ValueError(f"Duplicate dtype name={name!r}.")

        self._by_wire_code[wire_key] = spec
        self._by_dl_triple[spec.dl_triple] = spec
        self._by_numpy_dtype[spec.numpy_dtype] = spec
        self._resolve_cache[spec.numpy_dtype] = spec
        for name in all_names:
            self._by_name[name] = spec

    @property
    def all_specs(self) -> tuple[DTypeSpec, ...]:
        return tuple(self._by_wire_code.values())

    def from_wire_code(self, code: int | np.integer[Any]) -> DTypeSpec:
        if isinstance(code, bool) or not isinstance(code, (int, np.integer)):
            raise TypeError(
                f"Transport payload dtype code must be int, got {type(code).__name__}."
            )
        spec = self._by_wire_code.get(int(code))
        if spec is None:
            raise ValueError(f"Unsupported transport payload dtype code {code}.")
        return spec

    def from_dlpack_dtype(self, type_code: int, bits: int, lanes: int = 1) -> DTypeSpec:
        if lanes != 1:
            raise TypeError(
                f"Vectorized DLPack lanes={lanes} is not supported; expected lanes=1."
            )
        spec = self._by_dl_triple.get((type_code, bits, lanes))
        if spec is None:
            raise TypeError(
                "Unsupported DLPack dtype "
                f"(type_code={type_code}, bits={bits}, lanes={lanes})."
            )
        return spec

    def resolve(self, dtype: Any) -> DTypeSpec:
        if dtype is None:
            raise TypeError("Unsupported tensor dtype value None.")
        if isinstance(dtype, DTypeSpec):
            return dtype
        if isinstance(dtype, PayloadDType):
            return self.from_wire_code(int(dtype))
        if isinstance(dtype, (bool, int, np.integer)):
            raise TypeError(
                f"Unsupported tensor dtype value {dtype!r} ({type(dtype).__name__})."
            )

        try:
            cached = self._resolve_cache.get(dtype)
        except TypeError:
            cached = None
        if cached is not None:
            return cached

        if isinstance(dtype, np.dtype):
            if not dtype.isnative:
                raise TypeError(
                    f"Non-native byteorder dtype {dtype!r} is not supported."
                )
            spec = self._by_numpy_dtype.get(dtype)
            if spec is None:
                raise TypeError(f"Unsupported transport payload dtype {dtype}.")
            return spec

        if isinstance(dtype, str):
            normalized = dtype.strip()
            for prefix in ("torch.", "numpy.", "np.", "jnp.", "ml_dtypes."):
                if normalized.startswith(prefix):
                    normalized = normalized[len(prefix) :]
                    break
            spec = self._by_name.get(normalized)
            if spec is None:
                raise TypeError(f"Unsupported transport payload dtype {dtype!r}.")
            return spec

        if _is_torch_dtype(dtype):
            raw_name = str(dtype)
            normalized = raw_name.removeprefix("torch.")
            spec = self._by_name.get(normalized)
            if spec is None:
                raise TypeError(f"Unsupported transport payload dtype {dtype}.")
            self._resolve_cache[dtype] = spec
            return spec

        try:
            dt = np.dtype(dtype)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"Unsupported transport payload dtype {dtype!r}.") from exc
        if not dt.isnative:
            raise TypeError(f"Non-native byteorder dtype {dt!r} is not supported.")
        spec = self._by_numpy_dtype.get(dt)
        if spec is None:
            raise TypeError(f"Unsupported transport payload dtype {dt}.")
        try:
            self._resolve_cache[dtype] = spec
        except TypeError:
            pass
        return spec

    def to_numpy_dtype(self, dtype: Any) -> np.dtype[Any] | None:
        if dtype is None:
            return None
        return self.resolve(dtype).numpy_dtype

    def to_torch_dtype(self, dtype: Any, torch_mod: Any) -> Any:
        if dtype is None:
            return None
        if _is_torch_dtype(dtype):
            self.resolve(dtype)
            return dtype
        spec = self.resolve(dtype)
        if spec.torch_attr is None or not hasattr(torch_mod, spec.torch_attr):
            raise TypeError(f"PyTorch does not support tensor dtype {spec.name!r}.")
        return getattr(torch_mod, spec.torch_attr)

    def needs_dlpack_wrapper(self, dtype: Any) -> bool:
        return not self.resolve(dtype).numpy_native_dlpack

    def is_numba_supported(self, dtype: Any) -> bool:
        return self.resolve(dtype).numba_supported

    def cumsum_output_dtype(self, dtype: Any) -> np.dtype[Any]:
        spec = self.resolve(dtype)
        if spec.is_bool or (spec.is_signed_int and spec.bits < 64):
            return np.dtype(np.int64)
        if spec.is_unsigned_int and spec.bits < 64:
            return np.dtype(np.uint64)
        return spec.numpy_dtype

    def bincount_weight_output_dtype(self, dtype: Any) -> np.dtype[Any]:
        spec = self.resolve(dtype)
        if spec.is_complex:
            raise TypeError(f"bincount weights cannot use complex dtype {spec.name!r}.")
        if spec.is_bool or (spec.is_integer and spec.bits < 32):
            return np.dtype(np.float64)
        return spec.numpy_dtype

    def max_integer_sentinel(self, dtype: Any) -> int:
        spec = self.resolve(dtype)
        if not spec.is_integer:
            raise TypeError(
                f"Integer sentinel requires an integer dtype, got {spec.name!r}."
            )
        return np.iinfo(spec.numpy_dtype).max


def _build_default_registry() -> _DTypeRegistryImpl:
    registry = _DTypeRegistryImpl()
    core_specs = (
        DTypeSpec(
            name="int32",
            wire_code=PayloadDType.INT32,
            dl_code=DLDataTypeCode.INT,
            bits=32,
            numpy_dtype=np.dtype(np.int32),
            torch_attr="int32",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=True,
            safetensors_native=True,
        ),
        DTypeSpec(
            name="int64",
            wire_code=PayloadDType.INT64,
            dl_code=DLDataTypeCode.INT,
            bits=64,
            numpy_dtype=np.dtype(np.int64),
            torch_attr="int64",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=True,
            safetensors_native=True,
        ),
        DTypeSpec(
            name="uint32",
            wire_code=PayloadDType.UINT32,
            dl_code=DLDataTypeCode.UINT,
            bits=32,
            numpy_dtype=np.dtype(np.uint32),
            torch_attr="uint32",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=True,
            safetensors_native=True,
        ),
        DTypeSpec(
            name="uint64",
            wire_code=PayloadDType.UINT64,
            dl_code=DLDataTypeCode.UINT,
            bits=64,
            numpy_dtype=np.dtype(np.uint64),
            torch_attr="uint64",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=True,
            safetensors_native=True,
        ),
        DTypeSpec(
            name="float16",
            wire_code=PayloadDType.FLOAT16,
            dl_code=DLDataTypeCode.FLOAT,
            bits=16,
            numpy_dtype=np.dtype(np.float16),
            torch_attr="float16",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=False,
            safetensors_native=True,
        ),
        DTypeSpec(
            name="float32",
            wire_code=PayloadDType.FLOAT32,
            dl_code=DLDataTypeCode.FLOAT,
            bits=32,
            numpy_dtype=np.dtype(np.float32),
            torch_attr="float32",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=True,
            safetensors_native=True,
        ),
        DTypeSpec(
            name="float64",
            wire_code=PayloadDType.FLOAT64,
            dl_code=DLDataTypeCode.FLOAT,
            bits=64,
            numpy_dtype=np.dtype(np.float64),
            torch_attr="float64",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=True,
            safetensors_native=True,
        ),
        DTypeSpec(
            name="bfloat16",
            wire_code=PayloadDType.BFLOAT16,
            dl_code=DLDataTypeCode.BFLOAT,
            bits=16,
            numpy_dtype=np.dtype(ml_dtypes.bfloat16),
            torch_attr="bfloat16",
            numpy_native_dlpack=False,
            torch_native_dlpack=True,
            numba_supported=False,
            safetensors_native=False,
        ),
        DTypeSpec(
            name="bool",
            wire_code=PayloadDType.BOOL,
            dl_code=DLDataTypeCode.BOOL,
            bits=8,
            numpy_dtype=np.dtype(np.bool_),
            torch_attr="bool",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=True,
            safetensors_native=True,
            aliases=("bool_",),
        ),
        DTypeSpec(
            name="int8",
            wire_code=PayloadDType.INT8,
            dl_code=DLDataTypeCode.INT,
            bits=8,
            numpy_dtype=np.dtype(np.int8),
            torch_attr="int8",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=True,
            safetensors_native=True,
        ),
        DTypeSpec(
            name="int16",
            wire_code=PayloadDType.INT16,
            dl_code=DLDataTypeCode.INT,
            bits=16,
            numpy_dtype=np.dtype(np.int16),
            torch_attr="int16",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=True,
            safetensors_native=True,
        ),
        DTypeSpec(
            name="uint8",
            wire_code=PayloadDType.UINT8,
            dl_code=DLDataTypeCode.UINT,
            bits=8,
            numpy_dtype=np.dtype(np.uint8),
            torch_attr="uint8",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=True,
            safetensors_native=True,
        ),
        DTypeSpec(
            name="uint16",
            wire_code=PayloadDType.UINT16,
            dl_code=DLDataTypeCode.UINT,
            bits=16,
            numpy_dtype=np.dtype(np.uint16),
            torch_attr="uint16",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=True,
            safetensors_native=True,
        ),
        DTypeSpec(
            name="complex64",
            wire_code=PayloadDType.COMPLEX64,
            dl_code=DLDataTypeCode.COMPLEX,
            bits=64,
            numpy_dtype=np.dtype(np.complex64),
            torch_attr="complex64",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=True,
            safetensors_native=False,
        ),
        DTypeSpec(
            name="complex128",
            wire_code=PayloadDType.COMPLEX128,
            dl_code=DLDataTypeCode.COMPLEX,
            bits=128,
            numpy_dtype=np.dtype(np.complex128),
            torch_attr="complex128",
            numpy_native_dlpack=True,
            torch_native_dlpack=True,
            numba_supported=True,
            safetensors_native=False,
        ),
    )
    for spec in core_specs:
        registry.register(spec)

    optional_ml_dtypes = (
        (
            "float8_e4m3fn",
            PayloadDType.FLOAT8_E4M3FN,
            DLDataTypeCode.FLOAT8_E4M3FN,
            "float8_e4m3fn",
        ),
        (
            "float8_e5m2",
            PayloadDType.FLOAT8_E5M2,
            DLDataTypeCode.FLOAT8_E5M2,
            "float8_e5m2",
        ),
        (
            "float8_e4m3fnuz",
            PayloadDType.FLOAT8_E4M3FNUZ,
            DLDataTypeCode.FLOAT8_E4M3FNUZ,
            "float8_e4m3fnuz",
        ),
        (
            "float8_e5m2fnuz",
            PayloadDType.FLOAT8_E5M2FNUZ,
            DLDataTypeCode.FLOAT8_E5M2FNUZ,
            "float8_e5m2fnuz",
        ),
        (
            "float8_e4m3b11fnuz",
            PayloadDType.FLOAT8_E4M3B11FNUZ,
            DLDataTypeCode.FLOAT8_E4M3B11FNUZ,
            None,
        ),
        (
            "float8_e3m4",
            PayloadDType.FLOAT8_E3M4,
            DLDataTypeCode.FLOAT8_E3M4,
            None,
        ),
        (
            "float8_e4m3",
            PayloadDType.FLOAT8_E4M3,
            DLDataTypeCode.FLOAT8_E4M3,
            None,
        ),
        (
            "float8_e8m0fnu",
            PayloadDType.FLOAT8_E8M0FNU,
            DLDataTypeCode.FLOAT8_E8M0FNU,
            "float8_e8m0fnu",
        ),
    )
    for attr_name, wire_code, dl_code, torch_attr in optional_ml_dtypes:
        scalar_type = getattr(ml_dtypes, attr_name, None)
        if scalar_type is None:
            continue
        registry.register(
            DTypeSpec(
                name=attr_name,
                wire_code=wire_code,
                dl_code=dl_code,
                bits=8,
                numpy_dtype=np.dtype(scalar_type),
                torch_attr=torch_attr,
                numpy_native_dlpack=False,
                torch_native_dlpack=False,
                numba_supported=False,
                safetensors_native=False,
            )
        )
    return registry


DTypeRegistry = _build_default_registry()
