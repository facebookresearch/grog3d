# Adapted from TRELLIS.2 (https://github.com/microsoft/TRELLIS.2),
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Variable-length and sparse-voxel tensors with a per-scale spatial cache."""

from collections.abc import Callable
from fractions import Fraction
from typing import Any

import torch

_IndexLike = int | slice | list[int] | torch.Tensor


def _normalize_index(idx: _IndexLike, batch_size: int) -> Any:
    if isinstance(idx, int):
        idx = [idx]
    elif isinstance(idx, slice):
        idx = range(*idx.indices(batch_size))
    elif isinstance(idx, list):
        assert all(isinstance(i, int) for i in idx), (
            f"Only integer indices are supported: {idx}"
        )
    elif isinstance(idx, torch.Tensor):
        if idx.dtype == torch.bool:
            assert idx.shape == (batch_size,), f"Invalid index shape: {idx.shape}"
            idx = idx.nonzero().squeeze(1)
        elif idx.dtype in [torch.int32, torch.int64]:
            assert len(idx.shape) == 1, f"Invalid index shape: {idx.shape}"
        else:
            raise ValueError(f"Unknown index type: {idx.dtype}")
    else:
        raise ValueError(f"Unknown index type: {type(idx)}")
    return idx


def _parse_to_args(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Any, Any, bool, bool]:
    device = None
    dtype = None
    if len(args) == 2:
        device, dtype = args
    elif len(args) == 1:
        if isinstance(args[0], torch.dtype):
            dtype = args[0]
        else:
            device = args[0]
    if "dtype" in kwargs:
        assert dtype is None, "to() received multiple values for argument 'dtype'"
        dtype = kwargs["dtype"]
    if "device" in kwargs:
        assert device is None, "to() received multiple values for argument 'device'"
        device = kwargs["device"]
    return device, dtype, kwargs.get("non_blocking", False), kwargs.get("copy", False)


class VarLenTensor:
    """Batch of variable-length sequences stored as one packed `feats` tensor.

    Args:
        feats: Packed features `(T, *C)`.
        layout: One slice into `feats` per batch element.
    """

    def __init__(self, feats: torch.Tensor, layout: list[slice] | None = None) -> None:
        self.feats = feats
        self.layout = layout if layout is not None else [slice(0, feats.shape[0])]
        self._cache = {}

    @staticmethod
    def layout_from_seqlen(seqlen: list[int]) -> list[slice]:
        """Create a layout from a list of sequence lengths."""
        layout = []
        start = 0
        for n in seqlen:
            layout.append(slice(start, start + n))
            start += n
        return layout

    def __len__(self) -> int:
        return len(self.layout)

    @property
    def shape(self) -> torch.Size:
        return torch.Size([len(self.layout), *self.feats.shape[1:]])

    def dim(self) -> int:
        return len(self.shape)

    @property
    def ndim(self) -> int:
        return self.dim()

    @property
    def dtype(self) -> torch.dtype:
        return self.feats.dtype

    @property
    def device(self) -> torch.device:
        return self.feats.device

    @property
    def seqlen(self) -> torch.Tensor:
        if "seqlen" not in self._cache:
            self._cache["seqlen"] = torch.tensor(
                [s.stop - s.start for s in self.layout],
                dtype=torch.long,
                device=self.device,
            )
        return self._cache["seqlen"]

    @property
    def batch_boardcast_map(self) -> torch.Tensor:
        """Batch index of every packed row."""
        if "batch_boardcast_map" not in self._cache:
            self._cache["batch_boardcast_map"] = torch.repeat_interleave(
                torch.arange(len(self.layout), device=self.device),
                self.seqlen,
            )
        return self._cache["batch_boardcast_map"]

    def to(self, *args: Any, **kwargs: Any) -> "VarLenTensor":
        """Same contract as `torch.Tensor.to`, applied to `feats`."""
        device, dtype, non_blocking, copy = _parse_to_args(args, kwargs)
        new_feats = self.feats.to(
            device=device, dtype=dtype, non_blocking=non_blocking, copy=copy
        )
        return self.replace(new_feats)

    def type(self, dtype: torch.dtype) -> "VarLenTensor":
        return self.replace(self.feats.type(dtype))

    def float(self) -> "VarLenTensor":
        return self.replace(self.feats.float())

    def reshape(self, *shape: int) -> "VarLenTensor":
        return self.replace(self.feats.reshape(self.feats.shape[0], *shape))

    def unbind(self, dim: int) -> list["VarLenTensor"]:
        return varlen_unbind(self, dim)

    def replace(self, feats: torch.Tensor) -> "VarLenTensor":
        """Same layout and cache, new features."""
        new_tensor = VarLenTensor(feats=feats, layout=self.layout)
        new_tensor._cache = self._cache
        return new_tensor

    def __elemwise__(
        self, other: "torch.Tensor | VarLenTensor | float", op: Callable[..., Any]
    ) -> "VarLenTensor":
        if isinstance(other, torch.Tensor):
            try:
                other = torch.broadcast_to(other, self.shape)
                other = other[self.batch_boardcast_map]
            except Exception:
                pass
        if isinstance(other, VarLenTensor):
            other = other.feats
        return self.replace(op(self.feats, other))

    def __add__(self, other: "torch.Tensor | VarLenTensor | float") -> "VarLenTensor":
        return self.__elemwise__(other, torch.add)

    def __sub__(self, other: "torch.Tensor | VarLenTensor | float") -> "VarLenTensor":
        return self.__elemwise__(other, torch.sub)

    def __mul__(self, other: "torch.Tensor | VarLenTensor | float") -> "VarLenTensor":
        return self.__elemwise__(other, torch.mul)

    def __rmul__(self, other: "torch.Tensor | VarLenTensor | float") -> "VarLenTensor":
        return self.__elemwise__(other, torch.mul)

    def __truediv__(
        self, other: "torch.Tensor | VarLenTensor | float"
    ) -> "VarLenTensor":
        return self.__elemwise__(other, torch.div)

    def __getitem__(self, idx: _IndexLike) -> "VarLenTensor":
        idx = _normalize_index(idx, self.shape[0])
        new_feats = []
        new_layout = []
        start = 0
        for old_idx in idx:
            new_feats.append(self.feats[self.layout[old_idx]])
            new_layout.append(slice(start, start + len(new_feats[-1])))
            start += len(new_feats[-1])
        new_feats = torch.cat(new_feats, dim=0).contiguous()
        return VarLenTensor(feats=new_feats, layout=new_layout)

    def reduce(
        self, op: str, dim: int | tuple[int, ...] | None = None, keepdim: bool = False
    ) -> torch.Tensor:
        """Reduce over `dim`; reductions not over the token axis are per sequence."""
        if isinstance(dim, int):
            dim = (dim,)
        if op == "mean":
            red = self.feats.mean(dim=dim, keepdim=keepdim)
        elif op == "sum":
            red = self.feats.sum(dim=dim, keepdim=keepdim)
        elif op == "prod":
            red = self.feats.prod(dim=dim, keepdim=keepdim)
        else:
            raise ValueError(f"Unsupported reduce operation: {op}")
        if dim is None or 0 in dim:
            return red
        return torch.segment_reduce(red, reduce=op, lengths=self.seqlen)

    def mean(
        self, dim: int | tuple[int, ...] | None = None, keepdim: bool = False
    ) -> torch.Tensor:
        return self.reduce(op="mean", dim=dim, keepdim=keepdim)

    def std(
        self, dim: int | tuple[int, ...] | None = None, keepdim: bool = False
    ) -> torch.Tensor:
        mean = self.mean(dim=dim, keepdim=True)
        mean2 = self.replace(self.feats**2).mean(dim=dim, keepdim=True)
        return (mean2 - mean**2).sqrt()

    def __repr__(self) -> str:
        return f"VarLenTensor(shape={self.shape}, dtype={self.dtype}, device={self.device})"


def varlen_unbind(input: VarLenTensor, dim: int) -> list[VarLenTensor]:
    """Unbind a varlen tensor along `dim` (0 = batch)."""
    if dim == 0:
        return [input[i] for i in range(len(input))]
    feats = input.feats.unbind(dim)
    return [input.replace(f) for f in feats]


class SparseTensor(VarLenTensor):
    """Sparse voxel tensor: `feats (T, *C)` at int32 `coords (T, 1 + 3)` (batch first).

    Rows of one batch element must be contiguous. Derived data (layout, spatial
    shape, conv neighbour maps, RoPE phases) is cached per scale in `_spatial_cache`,
    which is shared by every tensor produced through `replace`.
    """

    def __init__(
        self,
        feats: torch.Tensor | None = None,
        coords: torch.Tensor | None = None,
        shape: torch.Size | None = None,
        *,
        data: dict[str, torch.Tensor] | None = None,
        scale: tuple[Fraction, ...] | None = None,
        spatial_cache: dict[str, Any] | None = None,
    ) -> None:
        self.data = data if data is not None else {"feats": feats, "coords": coords}
        self._shape = shape
        self._scale = (
            scale
            if scale is not None
            else (Fraction(1, 1), Fraction(1, 1), Fraction(1, 1))
        )
        self._spatial_cache = spatial_cache if spatial_cache is not None else {}

    def __cal_shape(self, feats: torch.Tensor, coords: torch.Tensor) -> torch.Size:
        shape = []
        shape.append(coords[:, 0].max().item() + 1)
        shape.extend([*feats.shape[1:]])
        return torch.Size(shape)

    def __cal_layout(self, coords: torch.Tensor, batch_size: int) -> list[slice]:
        seq_len = torch.bincount(coords[:, 0], minlength=batch_size)
        offset = torch.cumsum(seq_len, dim=0)
        return [
            slice((offset[i] - seq_len[i]).item(), offset[i].item())
            for i in range(batch_size)
        ]

    def __cal_spatial_shape(self, coords: torch.Tensor) -> torch.Size:
        return torch.Size((coords[:, 1:].max(0)[0] + 1).tolist())

    @property
    def shape(self) -> torch.Size:
        if self._shape is None:
            self._shape = self.__cal_shape(self.feats, self.coords)
        return self._shape

    @property
    def layout(self) -> list[slice]:
        layout = self.get_spatial_cache("layout")
        if layout is None:
            layout = self.__cal_layout(self.coords, self.shape[0])
            self.register_spatial_cache("layout", layout)
        return layout

    @property
    def spatial_shape(self) -> torch.Size:
        spatial_shape = self.get_spatial_cache("shape")
        if spatial_shape is None:
            spatial_shape = self.__cal_spatial_shape(self.coords)
            self.register_spatial_cache("shape", spatial_shape)
        return spatial_shape

    @property
    def feats(self) -> torch.Tensor:
        return self.data["feats"]

    @feats.setter
    def feats(self, value: torch.Tensor) -> None:
        self.data["feats"] = value

    @property
    def coords(self) -> torch.Tensor:
        return self.data["coords"]

    @coords.setter
    def coords(self, value: torch.Tensor) -> None:
        self.data["coords"] = value

    @property
    def dtype(self) -> torch.dtype:
        return self.feats.dtype

    @property
    def device(self) -> torch.device:
        return self.feats.device

    @property
    def seqlen(self) -> torch.Tensor:
        seqlen = self.get_spatial_cache("seqlen")
        if seqlen is None:
            seqlen = torch.tensor(
                [s.stop - s.start for s in self.layout],
                dtype=torch.long,
                device=self.device,
            )
            self.register_spatial_cache("seqlen", seqlen)
        return seqlen

    @property
    def batch_boardcast_map(self) -> torch.Tensor:
        """Batch index of every voxel."""
        batch_boardcast_map = self.get_spatial_cache("batch_boardcast_map")
        if batch_boardcast_map is None:
            batch_boardcast_map = torch.repeat_interleave(
                torch.arange(len(self.layout), device=self.device),
                self.seqlen,
            )
            self.register_spatial_cache("batch_boardcast_map", batch_boardcast_map)
        return batch_boardcast_map

    def to(self, *args: Any, **kwargs: Any) -> "SparseTensor":
        """Same contract as `torch.Tensor.to`; coords only change device."""
        device, dtype, non_blocking, copy = _parse_to_args(args, kwargs)
        new_feats = self.feats.to(
            device=device, dtype=dtype, non_blocking=non_blocking, copy=copy
        )
        new_coords = self.coords.to(device=device, non_blocking=non_blocking, copy=copy)
        return self.replace(new_feats, new_coords)

    def type(self, dtype: torch.dtype) -> "SparseTensor":
        return self.replace(self.feats.type(dtype))

    def float(self) -> "SparseTensor":
        return self.replace(self.feats.float())

    def reshape(self, *shape: int) -> "SparseTensor":
        return self.replace(self.feats.reshape(self.feats.shape[0], *shape))

    def unbind(self, dim: int) -> list["SparseTensor"]:
        return sparse_unbind(self, dim)

    def replace(
        self, feats: torch.Tensor, coords: torch.Tensor | None = None
    ) -> "SparseTensor":
        """Same coords (unless given), scale and spatial cache; new features."""
        new_data = {
            "feats": feats,
            "coords": self.data["coords"] if coords is None else coords,
        }
        return SparseTensor(
            data=new_data,
            shape=(
                torch.Size([self._shape[0]] + list(feats.shape[1:]))
                if self._shape is not None
                else None
            ),
            scale=self._scale,
            spatial_cache=self._spatial_cache,
        )

    def __elemwise__(
        self, other: "torch.Tensor | VarLenTensor | float", op: Callable[..., Any]
    ) -> "SparseTensor":
        if isinstance(other, torch.Tensor):
            try:
                other = torch.broadcast_to(other, self.shape)
                other = other[self.batch_boardcast_map]
            except Exception:
                pass
        if isinstance(other, VarLenTensor):
            other = other.feats
        return self.replace(op(self.feats, other))

    def __getitem__(self, idx: _IndexLike) -> "SparseTensor":
        idx = _normalize_index(idx, self.shape[0])
        new_coords = []
        new_feats = []
        new_layout = []
        new_shape = torch.Size([len(idx)] + list(self.shape[1:]))
        start = 0
        for new_idx, old_idx in enumerate(idx):
            new_coords.append(self.coords[self.layout[old_idx]].clone())
            new_coords[-1][:, 0] = new_idx
            new_feats.append(self.feats[self.layout[old_idx]])
            new_layout.append(slice(start, start + len(new_coords[-1])))
            start += len(new_coords[-1])
        new_coords = torch.cat(new_coords, dim=0).contiguous()
        new_feats = torch.cat(new_feats, dim=0).contiguous()
        new_tensor = SparseTensor(feats=new_feats, coords=new_coords, shape=new_shape)
        new_tensor.register_spatial_cache("layout", new_layout)
        return new_tensor

    def register_spatial_cache(self, key: str, value: Any) -> None:
        """Cache `value` under `key` at the current scale."""
        scale_key = str(self._scale)
        if scale_key not in self._spatial_cache:
            self._spatial_cache[scale_key] = {}
        self._spatial_cache[scale_key][key] = value

    def get_spatial_cache(self, key: str | None = None) -> Any:
        """Cached value for `key` at the current scale (or the whole scale dict)."""
        scale_key = str(self._scale)
        cur_scale_cache = self._spatial_cache.get(scale_key, {})
        if key is None:
            return cur_scale_cache
        return cur_scale_cache.get(key, None)

    def __repr__(self) -> str:
        return f"SparseTensor(shape={self.shape}, dtype={self.dtype}, device={self.device})"


def sparse_unbind(input: SparseTensor, dim: int) -> list[SparseTensor]:
    """Unbind a sparse tensor along `dim` (0 = batch)."""
    if dim == 0:
        return [input[i] for i in range(input.shape[0])]
    feats = input.feats.unbind(dim)
    return [input.replace(f) for f in feats]
