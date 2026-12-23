from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Protocol, cast, overload

import pytnl._algorithms as _algorithms
import pytnl._containers
from pytnl._algorithms import functionals

__all__ = [
    "functionals",
    "reduce",
    "reduceWithArgument",
]


# CUDA containers are matched structurally to avoid referring to the optional CUDA module in
# public annotations: host-only type checking does not resolve that module. The
# `__cuda_array_interface__` property restricts matching to CUDA-visible types (it also excludes
# distributed arrays, which do not expose a raw device pointer), the element accessors make the
# value type invariant so that bool/int/float/complex containers remain distinct, and `getSize`
# restricts matching to 1D array-like containers.
class _CudaBoolArray(Protocol):
    @property
    def __cuda_array_interface__(self) -> object: ...

    def getElement(self, i: int) -> bool: ...

    def setElement(self, i: int, value: bool) -> None: ...

    def getSize(self) -> int: ...


class _CudaIntArray(Protocol):
    @property
    def __cuda_array_interface__(self) -> object: ...

    def getElement(self, i: int) -> int: ...

    def setElement(self, i: int, value: int) -> None: ...

    def getSize(self) -> int: ...


class _CudaFloatArray(Protocol):
    @property
    def __cuda_array_interface__(self) -> object: ...

    def getElement(self, i: int) -> float: ...

    def setElement(self, i: int, value: float) -> None: ...

    def getSize(self) -> int: ...


class _CudaComplexArray(Protocol):
    @property
    def __cuda_array_interface__(self) -> object: ...

    def getElement(self, i: int) -> complex: ...

    def setElement(self, i: int, value: complex) -> None: ...

    def getSize(self) -> int: ...


# Host container types grouped by value type (bool arrays have no Vector variant).
type _HostBoolArray = pytnl._containers.Array_bool | pytnl._containers.ArrayView_bool | pytnl._containers.ArrayView_bool_const
type _HostIntArray = (
    pytnl._containers.Array_int
    | pytnl._containers.ArrayView_int
    | pytnl._containers.ArrayView_int_const
    | pytnl._containers.Vector_int
    | pytnl._containers.VectorView_int
    | pytnl._containers.VectorView_int_const
)
type _HostFloatArray = (
    pytnl._containers.Array_float
    | pytnl._containers.ArrayView_float
    | pytnl._containers.ArrayView_float_const
    | pytnl._containers.Vector_float
    | pytnl._containers.VectorView_float
    | pytnl._containers.VectorView_float_const
)
type _HostComplexArray = (
    pytnl._containers.Array_complex
    | pytnl._containers.ArrayView_complex
    | pytnl._containers.ArrayView_complex_const
    | pytnl._containers.Vector_complex
    | pytnl._containers.VectorView_complex
    | pytnl._containers.VectorView_complex_const
)

type _BoolArray = _HostBoolArray | _CudaBoolArray
type _IntArray = _HostIntArray | _CudaIntArray
type _FloatArray = _HostFloatArray | _CudaFloatArray
type _ComplexArray = _HostComplexArray | _CudaComplexArray


def _dispatch_array_function(name: str, *args: object) -> object:
    """Dispatch an array function to the Host or CUDA module according to the array argument."""
    module: object
    for arg in args:
        module_name = type(arg).__module__
        if module_name == pytnl._containers.__name__:
            module = _algorithms
            break
        if module_name == f"{pytnl._containers.__name__}_cuda":
            module = importlib.import_module(f"{_algorithms.__name__}_cuda")
            break
    else:
        arg_types = ", ".join(type(arg).__name__ for arg in args)
        raise TypeError(f"No supported array argument for '{name}': ({arg_types})")
    function = cast(Callable[..., object], getattr(module, name))
    return function(*args)


# NOTE: The overloads are grouped by the array value type and the result type of the reduction,
# following Python's numeric tower: bool arrays yield int for Plus/Multiplies (C++ integral
# promotion) and bool for Min/Max/LogicalAnd/LogicalOr, int and float arrays yield their own
# type for arithmetic and ordering reductions but bool for logical reductions, and complex
# arrays support only Plus/Multiplies. Unsupported combinations (e.g. Min on complex arrays,
# BitAnd on bool or float arrays) have no matching overload and are rejected with a TypeError.


@overload
def reduce(arg: _BoolArray, op: functionals.Min | functionals.Max | functionals.LogicalAnd | functionals.LogicalOr, /) -> bool: ...


@overload
def reduce(arg: _BoolArray, op: functionals.Plus | functionals.Multiplies, /) -> int: ...


@overload
def reduce(
    arg: _IntArray,
    op: functionals.Plus | functionals.Multiplies | functionals.Min | functionals.Max | functionals.BitAnd | functionals.BitOr | functionals.BitXor,
    /,
) -> int: ...


@overload
def reduce(arg: _IntArray, op: functionals.LogicalAnd | functionals.LogicalOr, /) -> bool: ...


@overload
def reduce(arg: _FloatArray, op: functionals.Plus | functionals.Multiplies | functionals.Min | functionals.Max, /) -> float: ...


@overload
def reduce(arg: _FloatArray, op: functionals.LogicalAnd | functionals.LogicalOr, /) -> bool: ...


@overload
def reduce(arg: _ComplexArray, op: functionals.Plus | functionals.Multiplies, /) -> complex: ...


def reduce(arg: object, op: object, /) -> object:
    """
    Reduce an array (or view) to a single value using the given reduction function object.

    The reduction runs in parallel on the device of the array (Host or Cuda). Supported
    containers are Array, Vector, ArrayView, VectorView and their const variants.

    The ``op`` must be an instance of one of the reduction function objects from
    `pytnl.algorithms.functionals`:

    - `Plus`, `Multiplies`: all value types (bool arrays yield int),
    - `Min`, `Max`, `LogicalAnd`, `LogicalOr`: bool, int and float arrays,
    - `BitAnd`, `BitOr`, `BitXor`: int arrays only.

    On an empty array, the identity element of the reduction is returned, e.g. 0 for
    `Plus`, 1 for `Multiplies`, the numeric-limits maximum for `Min`, True for
    `LogicalAnd` and False for `LogicalOr`.
    """
    return _dispatch_array_function("reduce", arg, op)


@overload
def reduceWithArgument(
    arg: _BoolArray,
    op: functionals.MinWithArg | functionals.MaxWithArg | functionals.AnyWithArg,
    /,
) -> tuple[bool, int]: ...


@overload
def reduceWithArgument(arg: _IntArray, op: functionals.MinWithArg | functionals.MaxWithArg, /) -> tuple[int, int]: ...


@overload
def reduceWithArgument(arg: _IntArray, op: functionals.AnyWithArg, /) -> tuple[bool, int]: ...


@overload
def reduceWithArgument(arg: _FloatArray, op: functionals.MinWithArg | functionals.MaxWithArg, /) -> tuple[float, int]: ...


@overload
def reduceWithArgument(arg: _FloatArray, op: functionals.AnyWithArg, /) -> tuple[bool, int]: ...


def reduceWithArgument(arg: object, op: object, /) -> object:
    """
    Reduce an array (or view) to a value-index pair using the given reduction function object.

    The reduction runs in parallel on the device of the array (Host or Cuda). Supported
    containers are Array, Vector, ArrayView, VectorView and their const variants.

    The ``op`` must be an instance of one of the reduction function objects with argument from
    `pytnl.algorithms.functionals`:

    - `MinWithArg`, `MaxWithArg`: bool, int and float arrays, returning `(value, index)` of
      the minimum/maximum element (the lowest index wins on ties),
    - `AnyWithArg`: bool, int and float arrays, returning `(found, index)` of the first
      nonzero element.

    On an empty array, the identity element with index 0 is returned, e.g. `(max, 0)` for
    `MinWithArg` and `(False, 0)` for `AnyWithArg`.
    """
    return _dispatch_array_function("reduceWithArgument", arg, op)
