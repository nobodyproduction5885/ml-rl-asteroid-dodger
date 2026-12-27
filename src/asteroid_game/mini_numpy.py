# pragma: simplecov-ignore-file
"""Minimal NumPy compatibility layer for environments without the real package."""

from __future__ import annotations

import math
import random as _random
from builtins import all as _builtins_all
from typing import List, Sequence


class _DType:
    def __init__(self, name: str, caster):
        self.name = name
        self._caster = caster

    def __call__(self, value):
        return self._caster(value)

    def cast(self, value):
        return self._caster(value)

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"mini_numpy.{self.name}"


float32 = _DType("float32", float)
float64 = _DType("float64", float)
int64 = _DType("int64", int)
bool_ = _DType("bool_", bool)
floating = float


class ndarray:
    def __init__(self, data, dtype: _DType | None = None):
        self._dtype = dtype or float32
        self._data = _coerce(data, self._dtype)

    @property
    def dtype(self):
        return self._dtype

    @property
    def shape(self):
        return _infer_shape(self._data)

    @property
    def size(self) -> int:
        return _count_elements(self._data)

    def copy(self):
        return ndarray(_copy_structure(self._data), dtype=self._dtype)

    def tolist(self):
        return _copy_structure(self._data)

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, item):
        return self._data[item]

    def __setitem__(self, key, value):
        if isinstance(key, slice):
            values = value
            if isinstance(values, ndarray):
                values = values.tolist()
            self._data[key] = [_cast_scalar(v, self._dtype) for v in values]
        else:
            self._data[key] = _cast_scalar(value, self._dtype)

    def _compare(self, other, op):
        if isinstance(other, ndarray):
            other_values = other.tolist()
        else:
            other_values = other
        return ndarray(_compare_structure(self._data, other_values, op), dtype=bool_)

    def __ge__(self, other):
        return self._compare(other, lambda a, b: a >= b)

    def __le__(self, other):
        return self._compare(other, lambda a, b: a <= b)

    def __gt__(self, other):
        return self._compare(other, lambda a, b: a > b)

    def __lt__(self, other):
        return self._compare(other, lambda a, b: a < b)


def array(data, dtype=None):
    return ndarray(data, dtype=dtype)


def asarray(data, dtype=None):
    if isinstance(data, ndarray) and dtype is None:
        return data
    return ndarray(data, dtype=dtype)


def zeros(shape, dtype=None):
    dtype = dtype or float32
    if isinstance(shape, int):
        size = shape
        data = [_cast_scalar(0, dtype) for _ in range(size)]
    else:
        size = math.prod(shape)
        data = [_cast_scalar(0, dtype) for _ in range(size)]
        for dim in reversed(shape[:-1]):
            chunk_size = len(data) // dim
            data = [data[i * chunk_size : (i + 1) * chunk_size] for i in range(dim)]
    return ndarray(data, dtype=dtype)


def stack(arrays: Sequence[ndarray], dtype=None):
    dtype = dtype or (arrays[0].dtype if arrays else float32)
    stacked = [_ensure_list(a) for a in arrays]
    return ndarray(stacked, dtype=dtype)


def clip(arr, min_value, max_value):
    if isinstance(arr, ndarray):
        data = arr.tolist()
        clipped = _clip_structure(data, min_value, max_value)
        return ndarray(clipped, dtype=arr.dtype)
    if isinstance(arr, (list, tuple)):
        return ndarray(_clip_structure(arr, min_value, max_value), dtype=float32)
    return max(min_value, min(max_value, arr))


def all(arr) -> bool:
    if isinstance(arr, ndarray):
        values = _flatten(arr.tolist())
    else:
        values = _flatten(arr)
    return _builtins_all(values)


def _ensure_list(arr) -> List:
    if isinstance(arr, ndarray):
        return arr.tolist()
    return list(arr)


def _coerce(data, dtype: _DType):
    if isinstance(data, ndarray):
        return _coerce(data.tolist(), dtype)
    if isinstance(data, (list, tuple)):
        return [_coerce(item, dtype) for item in data]
    return _cast_scalar(data, dtype)


def _cast_scalar(value, dtype: _DType):
    if isinstance(value, bool) and dtype is not bool_:
        return dtype.cast(float(value))
    return dtype.cast(value)


def _copy_structure(data):
    if isinstance(data, list):
        return [_copy_structure(item) for item in data]
    return data


def _compare_structure(a, b, op):
    if isinstance(a, list):
        if isinstance(b, list):
            return [_compare_structure(x, y, op) for x, y in zip(a, b)]
        return [_compare_structure(x, b, op) for x in a]
    if isinstance(b, list):
        return [_compare_structure(a, y, op) for y in b]
    return bool(op(a, b))


def _clip_structure(data, min_value, max_value):
    if isinstance(data, list):
        return [_clip_structure(item, min_value, max_value) for item in data]
    return max(min_value, min(max_value, data))


def _flatten(data):
    if isinstance(data, list):
        for item in data:
            yield from _flatten(item)
    else:
        yield data


def _infer_shape(data):
    if isinstance(data, list):
        if not data:
            return (0,)
        return (len(data),) + _infer_shape(data[0])
    return ()


def _count_elements(data) -> int:
    if isinstance(data, list):
        return sum(_count_elements(item) for item in data)
    return 1


class _RandomModule:
    def __init__(self):
        self._rng = _random.Random()

    def seed(self, seed: int) -> None:
        self._rng.seed(seed)

    def randint(self, low: int, high: int | None = None, size: int | None = None):
        if high is None:
            high = low
            low = 0
        if size is None:
            return self._rng.randrange(low, high)
        return ndarray(
            [self._rng.randrange(low, high) for _ in range(size)], dtype=int64
        )


random = _RandomModule()

__all__ = [
    "array",
    "asarray",
    "zeros",
    "stack",
    "clip",
    "all",
    "ndarray",
    "float32",
    "float64",
    "int64",
    "bool_",
    "floating",
    "random",
]
