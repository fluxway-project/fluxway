"""Zero-copy DLPack v0.8/v1.0 C-ABI bridge and host serialization helpers."""

from __future__ import annotations

import ctypes
import inspect
import sys
import threading
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

if TYPE_CHECKING:
    from typing_extensions import CapsuleType

from fluxway.common.tensor.dtype import (
    DLDeviceType,
    DTypeRegistry,
    DTypeSpec,
    is_gpu_device_type,
)

_DLPACK_FLAG_READ_ONLY = 1 << 0
_DLPACK_FLAG_IS_COPIED = 1 << 1
_DLPACK_NAME_BYTES = b"dltensor"
_DLPACK_USED_NAME_BYTES = b"used_dltensor"
_DLPACK_VERSIONED_NAME_BYTES = b"dltensor_versioned"
_DLPACK_USED_VERSIONED_NAME_BYTES = b"used_dltensor_versioned"

# Immortal C buffers for PyCapsule_New / PyCapsule_SetName (which store raw char*).
_DLPACK_NAME_BUF = ctypes.create_string_buffer(_DLPACK_NAME_BYTES)
_DLPACK_USED_NAME_BUF = ctypes.create_string_buffer(_DLPACK_USED_NAME_BYTES)
_DLPACK_VERSIONED_NAME_BUF = ctypes.create_string_buffer(_DLPACK_VERSIONED_NAME_BYTES)
_DLPACK_USED_VERSIONED_NAME_BUF = ctypes.create_string_buffer(
    _DLPACK_USED_VERSIONED_NAME_BYTES
)


class _DLPackVersion(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32)]


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("type_code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DLManagedTensorDeleter = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DLManagedTensorDeleter),
]


class _DLManagedTensorVersioned(ctypes.Structure):
    pass


_DLManagedTensorVersionedDeleter = ctypes.CFUNCTYPE(
    None, ctypes.POINTER(_DLManagedTensorVersioned)
)
_DLManagedTensorVersioned._fields_ = [
    ("version", _DLPackVersion),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DLManagedTensorVersionedDeleter),
    ("flags", ctypes.c_uint64),
    ("dl_tensor", _DLTensor),
]

_PyCapsuleDestructor = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

_pyapi = ctypes.pythonapi
_pyapi.PyCapsule_New.restype = ctypes.py_object
_pyapi.PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _PyCapsuleDestructor]
_pyapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
_pyapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_pyapi.PyCapsule_IsValid.restype = ctypes.c_int
_pyapi.PyCapsule_IsValid.argtypes = [ctypes.py_object, ctypes.c_char_p]
_pyapi.PyCapsule_SetName.restype = ctypes.c_int
_pyapi.PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]

_is_valid_addr = ctypes.cast(_pyapi.PyCapsule_IsValid, ctypes.c_void_p).value
_get_pointer_addr = ctypes.cast(_pyapi.PyCapsule_GetPointer, ctypes.c_void_p).value
if _is_valid_addr is None or _get_pointer_addr is None:
    raise RuntimeError("Failed to resolve CPython PyCapsule C-API symbols.")
_raw_capsule_is_valid = ctypes.PYFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p
)(_is_valid_addr)
_raw_capsule_get_pointer = ctypes.PYFUNCTYPE(
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
)(_get_pointer_addr)

_EXPORT_LOCK = threading.Lock()
_EXPORT_REGISTRY: dict[int, tuple[Any, ...]] = {}

_NUMPY_DLPACK_PARAMS = frozenset(inspect.signature(np.ndarray.__dlpack__).parameters)
_DLPACK_MAX_VERSION_SUPPORT: dict[type, bool] = {}
_CUPY_PROBED = False
_CUPY_MODULE: Any | None = None


def _get_cupy_module() -> Any | None:
    global _CUPY_PROBED, _CUPY_MODULE
    existing = sys.modules.get("cupy")
    if existing is not None:
        return existing
    if _CUPY_PROBED:
        return _CUPY_MODULE
    _CUPY_PROBED = True
    try:
        import cupy as _cp  # type: ignore
    except ImportError:
        _CUPY_MODULE = None
    else:
        _CUPY_MODULE = _cp
    return _CUPY_MODULE


def _supports_dlpack_max_version(obj: Any) -> bool:
    cls = type(obj)
    cached = _DLPACK_MAX_VERSION_SUPPORT.get(cls)
    if cached is not None:
        return cached
    try:
        sig = inspect.signature(obj.__dlpack__)
        supported = "max_version" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        supported = False
    _DLPACK_MAX_VERSION_SUPPORT[cls] = supported
    return supported


def _export_dlpack_capsule(obj: Any) -> object:
    if _supports_dlpack_max_version(obj):
        return obj.__dlpack__(max_version=(1, 0))
    return obj.__dlpack__()


def _release_export_token(
    token: int | None,
    *,
    _lock: threading.Lock = _EXPORT_LOCK,
    _registry: dict[int, tuple[Any, ...]] = _EXPORT_REGISTRY,
) -> None:
    if not token:
        return
    with _lock:
        entry = _registry.pop(token, None)
    del entry


@_DLManagedTensorDeleter
def _v08_deleter(
    ptr: Any,
    _release: Any = _release_export_token,
) -> None:
    if ptr:
        _release(ptr.contents.manager_ctx)


@_DLManagedTensorVersionedDeleter
def _v10_deleter(
    ptr: Any,
    _release: Any = _release_export_token,
) -> None:
    if ptr:
        _release(ptr.contents.manager_ctx)


@_PyCapsuleDestructor
def _v08_capsule_destructor(
    capsule_ptr: int,
    _is_valid: Any = _raw_capsule_is_valid,
    _get_ptr: Any = _raw_capsule_get_pointer,
    _name: bytes = _DLPACK_NAME_BYTES,
    _cls: type[_DLManagedTensor] = _DLManagedTensor,
    _release: Any = _release_export_token,
) -> None:
    if _is_valid(capsule_ptr, _name):
        ptr = _get_ptr(capsule_ptr, _name)
        if ptr:
            managed = _cls.from_address(ptr)
            _release(managed.manager_ctx)


@_PyCapsuleDestructor
def _v10_capsule_destructor(
    capsule_ptr: int,
    _is_valid: Any = _raw_capsule_is_valid,
    _get_ptr: Any = _raw_capsule_get_pointer,
    _name: bytes = _DLPACK_VERSIONED_NAME_BYTES,
    _cls: type[_DLManagedTensorVersioned] = _DLManagedTensorVersioned,
    _release: Any = _release_export_token,
) -> None:
    if _is_valid(capsule_ptr, _name):
        ptr = _get_ptr(capsule_ptr, _name)
        if ptr:
            managed = _cls.from_address(ptr)
            _release(managed.manager_ctx)


def _build_dl_tensor(
    array: np.ndarray[Any, Any],
    spec: DTypeSpec,
) -> tuple[_DLTensor, Any, Any]:
    ndim = array.ndim
    itemsize = spec.itemsize
    shape_arr = (ctypes.c_int64 * ndim)(*array.shape) if ndim > 0 else None
    strides_arr: Any = None
    if ndim > 0:
        if any(stride % itemsize != 0 for stride in array.strides):
            raise BufferError(
                f"Cannot export array with unaligned strides {array.strides} "
                f"for itemsize={itemsize}."
            )
        strides_arr = (ctypes.c_int64 * ndim)(
            *(stride // itemsize for stride in array.strides)
        )
    data_ptr = int(array.__array_interface__["data"][0])
    dlt = _DLTensor()
    dlt.data = ctypes.c_void_p(data_ptr)
    dlt.device = _DLDevice(int(DLDeviceType.CPU), 0)
    dlt.ndim = ndim
    dlt.dtype = _DLDataType(int(spec.dl_code), spec.bits, spec.lanes)
    dlt.shape = shape_arr
    dlt.strides = strides_arr
    dlt.byte_offset = 0
    return dlt, shape_arr, strides_arr


def _export_custom_dlpack_cpu(
    array: np.ndarray[Any, Any],
    spec: DTypeSpec,
    *,
    max_version: tuple[int, int] | None,
    dl_device: tuple[int, int] | None,
    copy: bool | None,
) -> object:
    if dl_device is not None and tuple(dl_device) != (int(DLDeviceType.CPU), 0):
        raise BufferError(
            f"Cannot export CPU array to DLPack device {tuple(dl_device)!r}."
        )
    use_versioned = max_version is not None and tuple(max_version) >= (1, 0)
    source = array
    if copy is True:
        source = array.copy()
    elif not source.flags.writeable and not use_versioned:
        raise BufferError(
            "Cannot export readonly array via DLPack v0.8 without copy=True."
        )

    dlt, shape_arr, strides_arr = _build_dl_tensor(source, spec)
    if use_versioned:
        managed = _DLManagedTensorVersioned()
        managed.version = _DLPackVersion(1, 0)
        managed.flags = (0 if source.flags.writeable else _DLPACK_FLAG_READ_ONLY) | (
            _DLPACK_FLAG_IS_COPIED if copy is True else 0
        )
        managed.dl_tensor = dlt
        token = ctypes.addressof(managed)
        managed.manager_ctx = ctypes.c_void_p(token)
        managed.deleter = _v10_deleter
        with _EXPORT_LOCK:
            _EXPORT_REGISTRY[token] = (managed, shape_arr, strides_arr, source)
        try:
            return _pyapi.PyCapsule_New(
                ctypes.byref(managed),
                _DLPACK_VERSIONED_NAME_BUF,
                _v10_capsule_destructor,
            )
        except BaseException:
            _release_export_token(token)
            raise

    managed_v08 = _DLManagedTensor()
    managed_v08.dl_tensor = dlt
    token = ctypes.addressof(managed_v08)
    managed_v08.manager_ctx = ctypes.c_void_p(token)
    managed_v08.deleter = _v08_deleter
    with _EXPORT_LOCK:
        _EXPORT_REGISTRY[token] = (managed_v08, shape_arr, strides_arr, source)
    try:
        return _pyapi.PyCapsule_New(
            ctypes.byref(managed_v08),
            _DLPACK_NAME_BUF,
            _v08_capsule_destructor,
        )
    except BaseException:
        _release_export_token(token)
        raise


class DLPackCompatibleNDArray(np.ndarray):
    """NumPy ndarray subclass providing DLPack v0.8/v1.0 for extended dtypes."""

    def __dlpack__(
        self,
        /,
        *,
        stream: int | Any | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> CapsuleType:
        spec = DTypeRegistry.resolve(self.dtype)
        if not spec.numpy_native_dlpack:
            return cast(
                "CapsuleType",
                _export_custom_dlpack_cpu(
                    self,
                    spec,
                    max_version=max_version,
                    dl_device=dl_device,
                    copy=copy,
                ),
            )
        if dl_device is not None and tuple(dl_device) != (int(DLDeviceType.CPU), 0):
            raise BufferError(
                f"Cannot export CPU array to DLPack device {tuple(dl_device)!r}."
            )
        target: np.ndarray[Any, Any] = self
        kwargs: dict[str, Any] = {"stream": stream}
        if "max_version" in _NUMPY_DLPACK_PARAMS and max_version is not None:
            kwargs["max_version"] = max_version
        if "dl_device" in _NUMPY_DLPACK_PARAMS and dl_device is not None:
            kwargs["dl_device"] = dl_device
        if "copy" in _NUMPY_DLPACK_PARAMS and copy is not None:
            kwargs["copy"] = copy
        elif copy is True:
            target = np.array(self, copy=True)
        return np.ndarray.__dlpack__(target, **kwargs)

    def __dlpack_device__(self, /) -> tuple[Literal[1], Literal[0]]:
        return (1, 0)

    def __array_wrap__(
        self,
        array: np.ndarray[Any, Any],
        context: Any = None,
        return_scalar: bool = False,
    ) -> Any:
        if return_scalar:
            return array[()]
        if isinstance(
            array, DLPackCompatibleNDArray
        ) and not DTypeRegistry.needs_dlpack_wrapper(array.dtype):
            return array.view(np.ndarray)
        return array


def strip_dlpack_ndarray_subclass(arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return a plain np.ndarray view when given a subclass (required by Numba)."""
    if type(arr) is not np.ndarray:
        return arr.view(np.ndarray)
    return arr


def ensure_dlpack_compatible_ndarray(
    arr: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    if not isinstance(arr, np.ndarray):
        raise TypeError(
            f"ensure_dlpack_compatible_ndarray requires np.ndarray, got {type(arr).__name__}."
        )
    if DTypeRegistry.needs_dlpack_wrapper(arr.dtype):
        if isinstance(arr, DLPackCompatibleNDArray):
            return arr
        return arr.view(DLPackCompatibleNDArray)
    if isinstance(arr, DLPackCompatibleNDArray):
        return arr.view(np.ndarray)
    return arr


class DLPackObject:
    """Wrapper adapting a DLPack PyCapsule into a DLPack-protocol object."""

    __slots__ = ("_capsule", "_device")

    def __init__(self, capsule: object, device: tuple[int, int] | None = None) -> None:
        self._capsule = capsule
        if device is None:
            _, dlt, _, _ = _inspect_capsule(capsule)
            self._device = (int(dlt.device.device_type), int(dlt.device.device_id))
        else:
            self._device = (device[0], device[1])

    def __dlpack__(
        self,
        /,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> CapsuleType:
        if dl_device is not None and tuple(dl_device) != self._device:
            raise BufferError(
                f"DLPackObject device {self._device} does not match "
                f"requested dl_device={tuple(dl_device)!r}."
            )
        if copy is True:
            raise BufferError(
                "DLPackObject wraps an already-exported capsule and cannot copy."
            )
        return cast("CapsuleType", self._capsule)

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._device


class _ConsumedDLPackOwner:
    """Owns one consumed DLManagedTensor and invokes its C deleter exactly once."""

    __slots__ = ("_ptr", "_versioned", "_released")
    _v08_cls = _DLManagedTensor
    _v10_cls = _DLManagedTensorVersioned
    _pointer = staticmethod(ctypes.pointer)

    def __init__(self, ptr: int, *, versioned: bool) -> None:
        self._ptr = ptr
        self._versioned = versioned
        self._released = False

    def __del__(self) -> None:
        if self._released or not self._ptr:
            return
        self._released = True
        if self._versioned:
            managed = self._v10_cls.from_address(self._ptr)
            if bool(managed.deleter):
                managed.deleter(self._pointer(managed))
            return
        managed_v08 = self._v08_cls.from_address(self._ptr)
        if bool(managed_v08.deleter):
            managed_v08.deleter(self._pointer(managed_v08))


class _DLPackHolder:
    """Module-level __array_interface__ carrier avoiding closure ref-cycles."""

    __slots__ = ("__array_interface__", "_owner")

    def __init__(
        self,
        array_interface: dict[str, Any],
        owner: _ConsumedDLPackOwner,
    ) -> None:
        self.__array_interface__ = array_interface
        self._owner = owner


class _WritableCPUView:
    """Module-level writable __array_interface__ carrier avoiding closure cycles."""

    __slots__ = ("__array_interface__", "_source")

    def __init__(self, source: np.ndarray[Any, Any]) -> None:
        iface = source.__array_interface__
        ptr, _ = iface["data"]
        new_iface = dict(iface)
        new_iface["data"] = (ptr, False)
        self.__array_interface__ = new_iface
        self._source = source


class _WritableGPUView:
    """Module-level writable __cuda_array_interface__ carrier avoiding closure cycles."""

    __slots__ = ("__cuda_array_interface__", "_source")

    def __init__(self, source: Any) -> None:
        iface = source.__cuda_array_interface__
        ptr, _ = iface["data"]
        new_iface = dict(iface)
        new_iface["data"] = (ptr, False)
        self.__cuda_array_interface__ = new_iface
        self._source = source


def _inspect_capsule(
    capsule: object,
) -> tuple[int, _DLTensor, bool, bool]:
    if _pyapi.PyCapsule_IsValid(capsule, _DLPACK_VERSIONED_NAME_BYTES):
        ptr = _pyapi.PyCapsule_GetPointer(capsule, _DLPACK_VERSIONED_NAME_BYTES)
        if not ptr:
            raise ValueError("Invalid dltensor_versioned capsule pointer.")
        managed = _DLManagedTensorVersioned.from_address(ptr)
        readonly = bool(managed.flags & _DLPACK_FLAG_READ_ONLY)
        return int(ptr), managed.dl_tensor, True, readonly

    if _pyapi.PyCapsule_IsValid(capsule, _DLPACK_NAME_BYTES):
        ptr = _pyapi.PyCapsule_GetPointer(capsule, _DLPACK_NAME_BYTES)
        if not ptr:
            raise ValueError("Invalid dltensor capsule pointer.")
        managed_v08 = _DLManagedTensor.from_address(ptr)
        return int(ptr), managed_v08.dl_tensor, False, False

    raise ValueError(
        "Invalid or already-consumed DLPack capsule: expected 'dltensor' or "
        "'dltensor_versioned'."
    )


def _is_torch_tensor(value: Any) -> bool:
    cls = type(value)
    return (
        cls.__module__.split(".", 1)[0] == "torch"
        and hasattr(value, "dtype")
        and hasattr(value, "device")
        and hasattr(value, "detach")
    )


def torch_cpu_tensor_to_numpy_zerocopy(tensor: Any) -> np.ndarray[Any, Any]:
    """Zero-copy view a CPU PyTorch tensor as a DLPack-compatible NumPy array."""
    if not _is_torch_tensor(tensor):
        raise TypeError(
            f"torch_cpu_tensor_to_numpy_zerocopy requires torch.Tensor, got {type(tensor).__name__}."
        )
    device_type, _ = tensor.__dlpack_device__()
    if device_type != int(DLDeviceType.CPU):
        raise ValueError(
            "torch_cpu_tensor_to_numpy_zerocopy requires a CPU tensor, "
            f"got DLPack device_type={device_type}."
        )
    spec = DTypeRegistry.resolve(tensor.dtype)
    detached = tensor.detach() if getattr(tensor, "requires_grad", False) else tensor
    if not spec.torch_native_dlpack:
        if spec.itemsize != 1:
            raise TypeError(
                f"Byte-view PyTorch bridge requires 1-byte dtype, got {spec.name!r}."
            )
        torch_mod = sys.modules[type(tensor).__module__.split(".", 1)[0]]
        raw_bytes = detached.view(torch_mod.uint8).numpy()
        return ensure_dlpack_compatible_ndarray(raw_bytes.view(spec.numpy_dtype))
    return _adopt_dlpack_cpu(detached)


def numpy_to_torch_cpu_zerocopy(
    arr: np.ndarray[Any, Any],
    torch_mod: Any,
) -> Any:
    """Zero-copy view a host NumPy array as a CPU PyTorch tensor for any supported dtype."""
    if not isinstance(arr, np.ndarray):
        raise TypeError(
            f"numpy_to_torch_cpu_zerocopy requires np.ndarray, got {type(arr).__name__}."
        )
    spec = DTypeRegistry.resolve(arr.dtype)
    torch_dtype = DTypeRegistry.to_torch_dtype(spec, torch_mod)
    prepared = prepare_dlpack_input(arr)
    if not spec.torch_native_dlpack:
        if spec.itemsize != 1:
            raise TypeError(
                f"Byte-view PyTorch bridge requires 1-byte dtype, got {spec.name!r}."
            )
        return torch_mod.from_numpy(prepared.view(np.uint8)).view(torch_dtype)
    return torch_mod.from_dlpack(prepared)


def torch_to_dlpack(tensor: Any) -> object:
    """Export a PyTorch tensor to a standard DLPack capsule across all supported dtypes."""
    if not _is_torch_tensor(tensor):
        return prepare_dlpack_input(tensor).__dlpack__()
    spec = DTypeRegistry.resolve(tensor.dtype)
    detached = tensor.detach() if getattr(tensor, "requires_grad", False) else tensor
    if not spec.torch_native_dlpack:
        device_type, _ = detached.__dlpack_device__()
        if device_type != int(DLDeviceType.CPU):
            raise TypeError(
                f"PyTorch does not support GPU DLPack export for dtype {spec.name!r}."
            )
        return torch_cpu_tensor_to_numpy_zerocopy(detached).__dlpack__()
    return detached.__dlpack__()


def torch_from_dlpack(capsule_or_obj: Any, torch_mod: Any) -> Any:
    """Zero-copy import a DLPack tensor or capsule into PyTorch across all supported dtypes."""
    if isinstance(capsule_or_obj, np.ndarray):
        return numpy_to_torch_cpu_zerocopy(capsule_or_obj, torch_mod)
    if _is_torch_tensor(capsule_or_obj):
        detached = (
            capsule_or_obj.detach()
            if getattr(capsule_or_obj, "requires_grad", False)
            else capsule_or_obj
        )
        spec = DTypeRegistry.resolve(detached.dtype)
        if not spec.torch_native_dlpack:
            device_type, _ = detached.__dlpack_device__()
            if device_type != int(DLDeviceType.CPU):
                raise TypeError(
                    f"PyTorch does not support GPU DLPack import for dtype {spec.name!r}."
                )
            return numpy_to_torch_cpu_zerocopy(
                torch_cpu_tensor_to_numpy_zerocopy(detached),
                torch_mod,
            )
        return torch_mod.from_dlpack(detached)

    capsule = (
        capsule_or_obj.__dlpack__()
        if hasattr(capsule_or_obj, "__dlpack__")
        else capsule_or_obj
    )
    _, dlt, is_versioned, _ = _inspect_capsule(capsule)
    spec = DTypeRegistry.from_dlpack_dtype(
        dlt.dtype.type_code,
        dlt.dtype.bits,
        dlt.dtype.lanes,
    )
    if not spec.torch_native_dlpack or (
        is_versioned and dlt.device.device_type == int(DLDeviceType.CPU)
    ):
        if dlt.device.device_type != int(DLDeviceType.CPU):
            raise TypeError(
                f"PyTorch does not support GPU DLPack import for dtype {spec.name!r}."
            )
        adopted = _adopt_dlpack_cpu(capsule)
        return numpy_to_torch_cpu_zerocopy(adopted, torch_mod)
    return torch_mod.from_dlpack(
        DLPackObject(capsule, device=(dlt.device.device_type, dlt.device.device_id))
    )


def _adopt_dlpack_cpu(capsule_or_obj: Any) -> np.ndarray[Any, Any]:
    """Zero-copy adopt a CPU DLPack tensor or capsule into a NumPy ndarray."""
    if _is_torch_tensor(capsule_or_obj):
        spec = DTypeRegistry.resolve(capsule_or_obj.dtype)
        if not spec.torch_native_dlpack:
            return torch_cpu_tensor_to_numpy_zerocopy(capsule_or_obj)
        if getattr(capsule_or_obj, "requires_grad", False):
            capsule_or_obj = capsule_or_obj.detach()
    if hasattr(capsule_or_obj, "__dlpack__") or not hasattr(
        capsule_or_obj, "__array__"
    ):
        capsule = (
            _export_dlpack_capsule(capsule_or_obj)
            if hasattr(capsule_or_obj, "__dlpack__")
            else capsule_or_obj
        )
        ptr, dlt, is_versioned, readonly = _inspect_capsule(capsule)
        if dlt.device.device_type != int(DLDeviceType.CPU):
            raise ValueError(
                "_adopt_dlpack_cpu requires CPU tensor "
                f"(device_type={int(DLDeviceType.CPU)}), got {dlt.device.device_type}."
            )

        spec = DTypeRegistry.from_dlpack_dtype(
            dlt.dtype.type_code,
            dlt.dtype.bits,
            dlt.dtype.lanes,
        )
        if not spec.numpy_native_dlpack:
            ndim = dlt.ndim
            if ndim < 0:
                raise ValueError(f"Invalid negative DLPack ndim={ndim}.")
            if ndim > 0 and not bool(dlt.shape):
                raise ValueError(
                    f"DLPack tensor with ndim={ndim} has NULL shape pointer."
                )
            used_name = (
                _DLPACK_USED_VERSIONED_NAME_BUF
                if is_versioned
                else _DLPACK_USED_NAME_BUF
            )
            if _pyapi.PyCapsule_SetName(capsule, used_name) != 0:
                raise RuntimeError("Failed to mark DLPack capsule as consumed.")
            owner = _ConsumedDLPackOwner(ptr, versioned=is_versioned)

            shape = tuple(int(dlt.shape[i]) for i in range(ndim)) if ndim > 0 else ()
            itemsize = spec.itemsize
            strides = (
                tuple(int(dlt.strides[i]) * itemsize for i in range(ndim))
                if ndim > 0 and bool(dlt.strides)
                else None
            )
            base_ptr = 0 if dlt.data is None else int(dlt.data)
            data_ptr = base_ptr + int(dlt.byte_offset)

            iface: dict[str, Any] = {
                "data": (data_ptr, readonly),
                "shape": shape,
                "typestr": f"|V{itemsize}",
                "version": 3,
            }
            if strides is not None:
                iface["strides"] = strides

            raw_arr = np.asarray(_DLPackHolder(iface, owner))
            return raw_arr.view(spec.numpy_dtype).view(DLPackCompatibleNDArray)

        obj = DLPackObject(
            capsule, device=(dlt.device.device_type, dlt.device.device_id)
        )
        return np.from_dlpack(obj)

    arr = capsule_or_obj.__array__()
    return ensure_dlpack_compatible_ndarray(arr)


def force_writable(arr: Any) -> Any:
    """Make a readonly array writable without copying when backing storage is mutable."""
    if not hasattr(arr, "flags") or not hasattr(arr.flags, "writeable"):
        return arr

    if isinstance(arr, np.ndarray):
        if arr.flags.writeable:
            return ensure_dlpack_compatible_ndarray(arr)
        try:
            arr.flags.writeable = True
            return ensure_dlpack_compatible_ndarray(arr)
        except ValueError:
            pass

        res = np.asarray(_WritableCPUView(arr))
        if res.dtype != arr.dtype:
            res = res.view(arr.dtype)
        return ensure_dlpack_compatible_ndarray(res)

    if not hasattr(arr, "__cuda_array_interface__"):
        return arr

    import cupy as cp

    if isinstance(arr, cp.ndarray):
        if arr.flags.writeable:
            return arr
        try:
            arr.flags.writeable = True
            return arr
        except ValueError:
            pass

    return cp.asarray(_WritableGPUView(arr))


def prepare_dlpack_input(value: Any) -> Any:
    writable = force_writable(value)
    if isinstance(writable, np.ndarray):
        return ensure_dlpack_compatible_ndarray(writable)
    return writable


def as_native_zerocopy(x: Any) -> Any:
    """Zero-copy normalize a tensor into native NumPy (CPU) or CuPy (GPU)."""
    if isinstance(x, np.ndarray):
        return ensure_dlpack_compatible_ndarray(x)

    cp_mod = None
    if hasattr(x, "__dlpack__") or hasattr(x, "__cuda_array_interface__"):
        cp_mod = _get_cupy_module()
        if cp_mod is not None and isinstance(x, cp_mod.ndarray):
            return x

    if hasattr(x, "__dlpack__"):
        if not hasattr(x, "__dlpack_device__"):
            raise TypeError(
                f"DLPack source {type(x).__name__} must expose __dlpack_device__."
            )
        source_device, _ = x.__dlpack_device__()
        if source_device == int(DLDeviceType.CPU):
            return _adopt_dlpack_cpu(x)
        if is_gpu_device_type(source_device):
            if cp_mod is None:
                raise RuntimeError(
                    "GPU DLPack adoption requires an available CuPy backend."
                )
            return cp_mod.from_dlpack(x)
        raise ValueError(f"unsupported DLPack source device {source_device!r}")

    if hasattr(x, "__cuda_array_interface__"):
        if cp_mod is None:
            raise RuntimeError(
                "CUDA array-interface adoption requires an available CuPy backend."
            )
        return cp_mod.asarray(x)

    raise TypeError(
        "as_native_zerocopy requires a NumPy, CuPy, DLPack, or CUDA array-interface "
        f"source, got {type(x).__name__}."
    )


def _owns_standalone_buffer(arr: np.ndarray[Any, Any]) -> bool:
    if arr.flags.owndata:
        return True
    base = arr.base
    return (
        isinstance(arr, DLPackCompatibleNDArray)
        and isinstance(base, np.ndarray)
        and base.flags.owndata
        and arr.dtype == base.dtype
        and arr.shape == base.shape
        and arr.strides == base.strides
    )


def ensure_cpu_serializable(arr: Any) -> Any:
    """Convert any device or foreign tensor into an owned host NumPy array for RPC."""
    if isinstance(arr, np.ndarray):
        owned = arr if _owns_standalone_buffer(arr) else arr.copy()
        return ensure_dlpack_compatible_ndarray(owned)

    if _is_torch_tensor(arr):
        cpu_tensor = arr.detach().cpu()
        adopted = torch_cpu_tensor_to_numpy_zerocopy(cpu_tensor)
        owned = adopted if _owns_standalone_buffer(adopted) else adopted.copy()
        return ensure_dlpack_compatible_ndarray(owned)

    if hasattr(arr, "__dlpack__") and hasattr(arr, "__dlpack_device__"):
        source_device, _ = arr.__dlpack_device__()
        if source_device == int(DLDeviceType.CPU):
            adopted = _adopt_dlpack_cpu(arr)
            owned = adopted if _owns_standalone_buffer(adopted) else adopted.copy()
            return ensure_dlpack_compatible_ndarray(owned)
        if is_gpu_device_type(source_device):
            if hasattr(arr, "__jax_array__") or hasattr(arr, "addressable_shards"):
                return ensure_dlpack_compatible_ndarray(np.asarray(arr))
            if hasattr(arr, "__cuda_array_interface__"):
                import cupy as cp

                return ensure_dlpack_compatible_ndarray(cp.asnumpy(cp.asarray(arr)))
            raise TypeError(
                f"Cannot move GPU DLPack tensor {type(arr).__name__} to host memory."
            )
        raise ValueError(f"unsupported DLPack source device {source_device!r}")

    if hasattr(arr, "__cuda_array_interface__"):
        import cupy as cp

        return ensure_dlpack_compatible_ndarray(cp.asnumpy(cp.asarray(arr)))

    if hasattr(arr, "__array__"):
        return ensure_dlpack_compatible_ndarray(np.asarray(arr))

    if hasattr(arr, "__dlpack__"):
        adopted = _adopt_dlpack_cpu(arr)
        owned = adopted.copy() if not adopted.flags.owndata else adopted
        return ensure_dlpack_compatible_ndarray(owned)

    return arr
