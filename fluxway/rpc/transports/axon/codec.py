"""Zero-pickle Cista flat-vector wire codec for AxonDataPlane."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from fluxway.common.tensor.dlpack import (
    decode_ndarray_bytes,
    encode_ndarray_bytes,
    prepare_cpu_view_for_object_store,
)
from fluxway.common.tensor.dtype import DLDeviceType, DTypeRegistry
from fluxway.common.tensor.protocol import dlpack_device
from fluxway.rpc.contracts import PayloadDeviceClass, TransportFrameEnvelope
from fluxway.rpc.primitives import is_payload_contiguous
from fluxway.transport.frame import (
    ENTRY_WIDTH,
    FRAME_WIDTH,
    PAYLOAD_WIDTH,
    TransportFrameHeader,
)

FLUXWAY_AXON_TRANSPORT_FRAMES_FN_ID: int = 0x4657_0001
FLUXWAY_AXON_CONTROL_FN_ID: int = 0x4657_0002

SLOT_TAG_HOST_INLINE = 0
SLOT_TAG_BULK_TENSOR = 1

_META_HEADER_WIDTH = 4
_HEADER_I32_TABLES_PER_FRAME = 4
_HEADER_I64_TABLES_PER_FRAME = 2


@dataclass(frozen=True, slots=True)
class PackedHeterogeneousBatch:
    """Single-pass split of a frame batch into host metadata vs homogeneous bulk tensors."""

    slot_map: tuple[int, ...]
    host_inline_segments: tuple[Any, ...]
    bulk_tensors: tuple[Any, ...]


def decode_slot_map_frames(
    slot_map: Sequence[int],
    num_frames: int,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Bounds-checked O(N) decoder for flat heterogeneous batch slot_map."""
    total_len = len(slot_map)
    cursor = 0
    decoded: list[tuple[tuple[int, int], ...]] = []
    for frame_idx in range(num_frames):
        if cursor >= total_len:
            raise ValueError(
                f"Heterogeneous batch slot_map truncated before frame {frame_idx} "
                f"(len={total_len})."
            )
        n_segs = slot_map[cursor]
        cursor += 1
        if n_segs < 0 or cursor + 2 * n_segs > total_len:
            raise ValueError(
                f"Heterogeneous batch slot_map invalid segment count {n_segs} at "
                f"frame {frame_idx} (cursor={cursor}, len={total_len})."
            )
        pairs: list[tuple[int, int]] = []
        for _ in range(n_segs):
            tag = slot_map[cursor]
            seg_index = slot_map[cursor + 1]
            if tag not in (SLOT_TAG_HOST_INLINE, SLOT_TAG_BULK_TENSOR):
                raise ValueError(
                    f"Heterogeneous batch slot_map invalid tag={tag} at frame {frame_idx}."
                )
            pairs.append((tag, seg_index))
            cursor += 2
        decoded.append(tuple(pairs))
    if cursor != total_len:
        raise ValueError(
            f"Heterogeneous batch slot_map length mismatch: consumed {cursor}, total {total_len}."
        )
    return tuple(decoded)


def pack_heterogeneous_batch(
    frames: tuple[TransportFrameEnvelope, ...],
    *,
    expected_device_class: PayloadDeviceClass,
    allow_host_metadata_with_cuda: bool = True,
    transport_name: str = "Axon",
) -> PackedHeterogeneousBatch:
    """Split *frames* in one pass into host-inline metadata and homogeneous bulk tensors."""
    slot_map: list[int] = []
    host_inline: list[Any] = []
    bulk_tensors: list[Any] = []
    bulk_dev_id: int | None = None

    for frame in frames:
        segs = frame.payload_segments
        slot_map.append(len(segs))
        for seg in segs:
            dev_type, dev_id = dlpack_device(seg, name=f"{transport_name} payload iov")
            if dev_type == int(DLDeviceType.CPU):
                seg_dev_class = PayloadDeviceClass.CPU
            elif dev_type == int(DLDeviceType.CUDA):
                seg_dev_class = PayloadDeviceClass.CUDA
            else:
                raise TypeError(
                    f"Unsupported DLPack device type {dev_type} for {transport_name} payload iov."
                )

            if seg_dev_class is expected_device_class:
                if expected_device_class is PayloadDeviceClass.CUDA:
                    if not is_payload_contiguous(
                        seg, transport_name=f"{transport_name} CUDA"
                    ):
                        raise ValueError(
                            f"{transport_name} CUDA transport requires contiguous payloads."
                        )
                    if bulk_dev_id is None:
                        bulk_dev_id = dev_id
                    elif dev_id != bulk_dev_id:
                        raise ValueError(
                            f"{transport_name} bulk tensor batch must share one CUDA device_id; "
                            f"got {bulk_dev_id} and {dev_id}."
                        )

                slot_map.append(SLOT_TAG_BULK_TENSOR)
                slot_map.append(len(bulk_tensors))
                bulk_tensors.append(seg)
            elif (
                allow_host_metadata_with_cuda
                and expected_device_class is PayloadDeviceClass.CUDA
                and seg_dev_class is PayloadDeviceClass.CPU
            ):
                slot_map.append(SLOT_TAG_HOST_INLINE)
                slot_map.append(len(host_inline))
                host_inline.append(seg)
            else:
                raise ValueError(
                    f"{transport_name} payload source device class does not match destination "
                    f"device class: source={seg_dev_class.value} destination={expected_device_class.value}."
                )

    return PackedHeterogeneousBatch(
        slot_map=tuple(slot_map),
        host_inline_segments=tuple(host_inline),
        bulk_tensors=tuple(bulk_tensors),
    )


def unpack_heterogeneous_batch(
    headers: tuple[Any, ...],
    slot_map: tuple[int, ...] | list[int],
    host_inline_segments: tuple[Any, ...] | list[Any],
    bulk_tensors: tuple[Any, ...] | list[Any],
) -> tuple[TransportFrameEnvelope, ...]:
    """Reconstruct TransportFrameEnvelopes from a PackedHeterogeneousBatch in O(N)."""
    decoded_frames = decode_slot_map_frames(slot_map, len(headers))
    return tuple(
        TransportFrameEnvelope(
            header=header,
            payload_segments=tuple(
                bulk_tensors[seg_index]
                if tag == SLOT_TAG_BULK_TENSOR
                else host_inline_segments[seg_index]
                for tag, seg_index in frame_pairs
            ),
        )
        for header, frame_pairs in zip(headers, decoded_frames, strict=True)
    )


def _concat_or_empty(
    parts: list[np.ndarray[Any, Any]],
    dtype: Any,
) -> np.ndarray[Any, Any]:
    if not parts:
        return np.empty(0, dtype=dtype)
    if len(parts) == 1:
        return np.ascontiguousarray(parts[0], dtype=dtype)
    return np.concatenate(parts)


def encode_batch_for_axon_raw(
    frames: tuple[TransportFrameEnvelope, ...],
    packed: PackedHeterogeneousBatch,
    *,
    sender_spmd_index: int,
) -> tuple[
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
]:
    """Encode frame headers and host-inline metadata into flat Cista-compatible host vectors."""
    frame_count = len(frames)
    meta_i32 = np.array(
        [
            sender_spmd_index,
            frame_count,
            len(packed.host_inline_segments),
            len(packed.bulk_tensors),
            *packed.slot_map,
        ],
        dtype=np.int32,
    )

    lengths: list[int] = []
    i32_parts: list[np.ndarray[Any, Any]] = []
    i64_parts: list[np.ndarray[Any, Any]] = []
    for frame in frames:
        h = frame.header
        f32 = h.frame_i32.ravel()
        e32 = h.entry_i32.ravel()
        p32 = h.payload_i32.ravel()
        s32 = h.shape_i32.ravel()
        g64 = h.global_shape_i64.ravel()
        c64 = h.compact_i64.ravel()
        lengths.extend((f32.size, e32.size, p32.size, s32.size, g64.size, c64.size))
        if f32.size:
            i32_parts.append(f32)
        if e32.size:
            i32_parts.append(e32)
        if p32.size:
            i32_parts.append(p32)
        if s32.size:
            i32_parts.append(s32)
        if g64.size:
            i64_parts.append(g64)
        if c64.size:
            i64_parts.append(c64)

    table_lengths_i32 = np.array(lengths, dtype=np.int32)
    all_i32 = _concat_or_empty(i32_parts, np.int32)
    all_i64 = _concat_or_empty(i64_parts, np.int64)

    host_desc: list[int] = []
    host_byte_parts: list[np.ndarray[Any, Any]] = []
    for seg in packed.host_inline_segments:
        arr = prepare_cpu_view_for_object_store(seg)
        if not isinstance(arr, np.ndarray):
            arr = np.ascontiguousarray(np.asarray(arr))
        byte_view, dtype_name, shape, nbytes = encode_ndarray_bytes(arr)
        wire_code = int(DTypeRegistry.resolve(dtype_name).wire_code)
        host_desc.append(wire_code)
        host_desc.append(len(shape))
        host_desc.extend(shape)
        host_desc.append(nbytes)
        if byte_view.size:
            host_byte_parts.append(byte_view)

    host_meta_desc_i64 = np.array(host_desc, dtype=np.int64)
    host_meta_bytes_u8 = _concat_or_empty(host_byte_parts, np.uint8)
    return (
        meta_i32,
        table_lengths_i32,
        all_i32,
        all_i64,
        host_meta_desc_i64,
        host_meta_bytes_u8,
    )


def decode_headers_from_axon_raw(
    meta_i32: np.ndarray[Any, Any],
    table_lengths_i32: np.ndarray[Any, Any],
    all_i32: np.ndarray[Any, Any],
    all_i64: np.ndarray[Any, Any],
) -> tuple[int, tuple[TransportFrameHeader, ...], list[int], int, int]:
    """Zero-copy decode of Axon raw header tables without touching bulk payload memory."""
    meta = np.asarray(meta_i32, dtype=np.int32).ravel()
    lengths = np.asarray(table_lengths_i32, dtype=np.int32).ravel()
    i32 = np.asarray(all_i32, dtype=np.int32).ravel()
    i64 = np.asarray(all_i64, dtype=np.int64).ravel()

    if meta.size < _META_HEADER_WIDTH:
        raise ValueError(
            f"Invalid Axon meta_i32 length {meta.size}; expected at least {_META_HEADER_WIDTH}."
        )
    sender_spmd_index = int(meta[0])
    frame_count = int(meta[1])
    host_meta_count = int(meta[2])
    expected_bulk_count = int(meta[3])
    if frame_count < 0 or host_meta_count < 0 or expected_bulk_count < 0:
        raise ValueError(
            "Invalid negative Axon header counts: "
            f"frame_count={frame_count}, host_meta_count={host_meta_count}, "
            f"expected_bulk_count={expected_bulk_count}."
        )
    tables_per_frame = _HEADER_I32_TABLES_PER_FRAME + _HEADER_I64_TABLES_PER_FRAME
    expected_lengths_size = frame_count * tables_per_frame
    if lengths.size != expected_lengths_size:
        raise ValueError(
            f"Invalid Axon table_lengths_i32 length {lengths.size}; "
            f"expected {expected_lengths_size} for {frame_count} frame(s)."
        )
    slot_map: list[int] = meta[_META_HEADER_WIDTH:].tolist()

    headers: list[TransportFrameHeader] = []
    i32_cursor = 0
    i64_cursor = 0
    len_cursor = 0
    lengths_list: list[int] = lengths.tolist()
    for _ in range(frame_count):
        f_len = lengths_list[len_cursor]
        e_len = lengths_list[len_cursor + 1]
        p_len = lengths_list[len_cursor + 2]
        s_len = lengths_list[len_cursor + 3]
        g_len = lengths_list[len_cursor + 4]
        c_len = lengths_list[len_cursor + 5]
        len_cursor += tables_per_frame

        if f_len != FRAME_WIDTH:
            raise ValueError(
                f"Invalid Axon frame_i32 length {f_len}; expected {FRAME_WIDTH}."
            )
        if e_len < 0 or p_len < 0 or s_len < 0 or g_len < 0 or c_len < 0:
            raise ValueError(
                f"Invalid negative Axon header table length: {(e_len, p_len, s_len, g_len, c_len)}."
            )
        if e_len % ENTRY_WIDTH != 0 or p_len % PAYLOAD_WIDTH != 0:
            raise ValueError(
                f"Misaligned Axon header table lengths: entry={e_len} (width {ENTRY_WIDTH}), "
                f"payload={p_len} (width {PAYLOAD_WIDTH})."
            )
        if i32_cursor + f_len + e_len + p_len + s_len > i32.size:
            raise ValueError(
                f"Truncated Axon all_i32 table: need {i32_cursor + f_len + e_len + p_len + s_len}, "
                f"have {i32.size}."
            )
        if i64_cursor + g_len + c_len > i64.size:
            raise ValueError(
                f"Truncated Axon all_i64 table: need {i64_cursor + g_len + c_len}, "
                f"have {i64.size}."
            )
        frame_i32 = i32[i32_cursor : i32_cursor + f_len]
        i32_cursor += f_len
        entry_i32 = i32[i32_cursor : i32_cursor + e_len].reshape(-1, ENTRY_WIDTH)
        i32_cursor += e_len
        payload_i32 = i32[i32_cursor : i32_cursor + p_len].reshape(-1, PAYLOAD_WIDTH)
        i32_cursor += p_len
        shape_i32 = i32[i32_cursor : i32_cursor + s_len]
        i32_cursor += s_len

        global_shape_i64 = i64[i64_cursor : i64_cursor + g_len]
        i64_cursor += g_len
        compact_i64 = i64[i64_cursor : i64_cursor + c_len]
        i64_cursor += c_len

        headers.append(
            TransportFrameHeader(
                frame_i32=frame_i32,
                entry_i32=entry_i32,
                payload_i32=payload_i32,
                shape_i32=shape_i32,
                global_shape_i64=global_shape_i64,
                compact_i64=compact_i64,
            )
        )

    if i32_cursor != i32.size or i64_cursor != i64.size:
        raise ValueError(
            "Trailing unconsumed Axon header bytes: "
            f"i32={i32_cursor}/{i32.size}, i64={i64_cursor}/{i64.size}."
        )

    return (
        sender_spmd_index,
        tuple(headers),
        slot_map,
        host_meta_count,
        expected_bulk_count,
    )


def decode_batch_from_axon_raw(
    meta_i32: np.ndarray[Any, Any],
    table_lengths_i32: np.ndarray[Any, Any],
    all_i32: np.ndarray[Any, Any],
    all_i64: np.ndarray[Any, Any],
    host_meta_desc_i64: np.ndarray[Any, Any],
    host_meta_bytes_u8: np.ndarray[Any, Any],
    bulk_tensors: tuple[Any, ...] | list[Any],
) -> tuple[int, tuple[TransportFrameEnvelope, ...]]:
    """Decode flat Cista-compatible host vectors + UcxBufferVec bulk tensors in O(N)."""
    (
        sender_spmd_index,
        headers,
        slot_map,
        host_meta_count,
        expected_bulk_count,
    ) = decode_headers_from_axon_raw(
        meta_i32,
        table_lengths_i32,
        all_i32,
        all_i64,
    )
    host_desc = np.asarray(host_meta_desc_i64, dtype=np.int64).ravel()
    host_bytes = np.asarray(host_meta_bytes_u8, dtype=np.uint8).ravel()

    if len(bulk_tensors) != expected_bulk_count:
        raise ValueError(
            f"Axon bulk tensor count mismatch: expected {expected_bulk_count}, "
            f"got {len(bulk_tensors)}."
        )

    host_inline: list[np.ndarray[Any, Any]] = []
    desc_cursor = 0
    byte_cursor = 0
    desc_list: list[int] = host_desc.tolist()
    desc_size = len(desc_list)
    for _ in range(host_meta_count):
        if desc_cursor + 2 > desc_size:
            raise ValueError(
                f"Truncated Axon host_meta_desc_i64 at cursor {desc_cursor}/{desc_size}."
            )
        wire_code = desc_list[desc_cursor]
        ndim = desc_list[desc_cursor + 1]
        desc_cursor += 2
        if ndim < 0 or desc_cursor + ndim + 1 > desc_size:
            raise ValueError(
                f"Invalid Axon host_meta_desc_i64 ndim={ndim} at cursor {desc_cursor}/{desc_size}."
            )
        shape = tuple(desc_list[desc_cursor : desc_cursor + ndim])
        desc_cursor += ndim
        nbytes = desc_list[desc_cursor]
        desc_cursor += 1
        if nbytes < 0 or byte_cursor + nbytes > host_bytes.size:
            raise ValueError(
                f"Truncated Axon host_meta_bytes_u8: need {byte_cursor + nbytes}, "
                f"have {host_bytes.size}."
            )
        dtype_name = DTypeRegistry.from_wire_code(wire_code).name
        raw_slice = host_bytes[byte_cursor : byte_cursor + nbytes]
        byte_cursor += nbytes
        host_inline.append(
            decode_ndarray_bytes(
                raw_slice,
                dtype_name,
                shape,
                expected_nbytes=nbytes,
            )
        )
    if desc_cursor != desc_size or byte_cursor != host_bytes.size:
        raise ValueError(
            "Trailing unconsumed Axon host metadata: "
            f"desc={desc_cursor}/{desc_size}, bytes={byte_cursor}/{host_bytes.size}."
        )

    envelopes = unpack_heterogeneous_batch(
        headers,
        slot_map,
        host_inline,
        bulk_tensors,
    )
    return sender_spmd_index, envelopes


__all__ = [
    "FLUXWAY_AXON_CONTROL_FN_ID",
    "FLUXWAY_AXON_TRANSPORT_FRAMES_FN_ID",
    "PackedHeterogeneousBatch",
    "SLOT_TAG_BULK_TENSOR",
    "SLOT_TAG_HOST_INLINE",
    "decode_batch_from_axon_raw",
    "decode_headers_from_axon_raw",
    "decode_slot_map_frames",
    "encode_batch_for_axon_raw",
    "pack_heterogeneous_batch",
    "unpack_heterogeneous_batch",
]
