from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Protocol, cast, overload

import pytnl._algorithms as _algorithms
import pytnl._containers
from pytnl._algorithms import functionals

__all__ = [
    "ascendingSort",
    "descendingSort",
    "exclusiveScan",
    "functionals",
    "inclusiveScan",
    "inplaceExclusiveScan",
    "inplaceInclusiveScan",
    "isAscending",
    "isDescending",
    "isSorted",
    "reduce",
    "reduceWithArgument",
    "sort",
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

# Host container types which can be used as scan outputs (mutable variants only, bool arrays
# have no Vector variant)
type _HostMutableBoolArray = pytnl._containers.Array_bool | pytnl._containers.ArrayView_bool
type _HostMutableIntArray = pytnl._containers.Array_int | pytnl._containers.ArrayView_int | pytnl._containers.Vector_int | pytnl._containers.VectorView_int
type _HostMutableFloatArray = (
    pytnl._containers.Array_float | pytnl._containers.ArrayView_float | pytnl._containers.Vector_float | pytnl._containers.VectorView_float
)
type _HostMutableComplexArray = (
    pytnl._containers.Array_complex | pytnl._containers.ArrayView_complex | pytnl._containers.Vector_complex | pytnl._containers.VectorView_complex
)

# NOTE: The CUDA protocols cannot exclude const views statically (they are structurally
# identical to the mutable views), so a const view passed as a mutable algorithm argument
# (a scan output or the array of an in-place sort) is rejected only at runtime, with a
# TypeError.
type _MutableBoolArray = _HostMutableBoolArray | _CudaBoolArray
type _MutableIntArray = _HostMutableIntArray | _CudaIntArray
type _MutableFloatArray = _HostMutableFloatArray | _CudaFloatArray
type _MutableComplexArray = _HostMutableComplexArray | _CudaComplexArray


def _dispatch_array_function(name: str, *args: object) -> object:
    """Dispatch an array function to the Host or CUDA module according to the array arguments.

    The module is selected by the first array argument. All array arguments (containers from
    pytnl._containers or pytnl._containers_cuda) must live on the same device, so e.g. the
    input and output of a scan are rejected if they mismatch.
    """
    host_module_name = pytnl._containers.__name__
    cuda_module_name = f"{pytnl._containers.__name__}_cuda"
    module: object = _algorithms
    array_module_name: str | None = None
    for arg in args:
        module_name = type(arg).__module__
        if module_name == host_module_name:
            if array_module_name is None:
                array_module_name = module_name
            elif module_name != array_module_name:
                raise TypeError(f"Array arguments of '{name}' must be on the same device: ({_type_names(args)})")
        elif module_name == cuda_module_name:
            if array_module_name is None:
                array_module_name = module_name
                module = importlib.import_module(f"{_algorithms.__name__}_cuda")
            elif module_name != array_module_name:
                raise TypeError(f"Array arguments of '{name}' must be on the same device: ({_type_names(args)})")
    if array_module_name is None:
        raise TypeError(f"No supported array argument for '{name}': ({_type_names(args)})")
    function = cast(Callable[..., object], getattr(module, name))
    return function(*args)


def _type_names(args: tuple[object, ...]) -> str:
    """Format the argument types with their modules, so Host and Cuda containers are distinct."""
    return ", ".join(f"{type(arg).__module__}.{type(arg).__name__}" for arg in args)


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


# NOTE: The scan overloads are grouped by the array value type, like the reduce overloads. The
# restrictions on the operations are the same as for reduce (minus the reductions with argument,
# which scans do not support). Unlike reduce, the result type is always the value type of the
# output array: on bool arrays, `Plus` acts as a logical OR and `Multiplies` as a logical AND,
# and on int and float arrays `LogicalAnd`/`LogicalOr` write 0/1 values of the array's type.
# The output (or the in-place array) must be a mutable container - const views are rejected.
# An exclusive scan writes the identity element of the operation as the first output element,
# e.g. 0 for `Plus`, 1 for `Multiplies`, the numeric-limits maximum for `Min`, True for
# `LogicalAnd` on bool arrays and 1 for `LogicalAnd` on int and float arrays (the identity
# which is idempotent under the operation, so the result is the same on Host and Cuda).


@overload
def inclusiveScan(
    input: _BoolArray,
    output: _MutableBoolArray,
    op: functionals.Plus | functionals.Multiplies | functionals.Min | functionals.Max | functionals.LogicalAnd | functionals.LogicalOr,
    /,
    begin: int = 0,
    end: int = 0,
    outputBegin: int = 0,
) -> None: ...


@overload
def inclusiveScan(
    input: _IntArray,
    output: _MutableIntArray,
    op: functionals.Plus
    | functionals.Multiplies
    | functionals.Min
    | functionals.Max
    | functionals.LogicalAnd
    | functionals.LogicalOr
    | functionals.BitAnd
    | functionals.BitOr
    | functionals.BitXor,
    /,
    begin: int = 0,
    end: int = 0,
    outputBegin: int = 0,
) -> None: ...


@overload
def inclusiveScan(
    input: _FloatArray,
    output: _MutableFloatArray,
    op: functionals.Plus | functionals.Multiplies | functionals.Min | functionals.Max | functionals.LogicalAnd | functionals.LogicalOr,
    /,
    begin: int = 0,
    end: int = 0,
    outputBegin: int = 0,
) -> None: ...


@overload
def inclusiveScan(
    input: _ComplexArray,
    output: _MutableComplexArray,
    op: functionals.Plus | functionals.Multiplies,
    /,
    begin: int = 0,
    end: int = 0,
    outputBegin: int = 0,
) -> None: ...


def inclusiveScan(input: object, output: object, op: object, /, begin: int = 0, end: int = 0, outputBegin: int = 0) -> None:
    """
    Compute an inclusive scan (prefix sum) of an input array into an output array.

    The scan runs in parallel on the device of the arrays (Host or Cuda). Supported containers
    are Array, Vector, ArrayView, VectorView and their const variants (the input may be const,
    the output must be mutable).

    The ``op`` must be an instance of one of the reduction function objects from
    `pytnl.algorithms.functionals`:

    - `Plus`, `Multiplies`: all value types,
    - `Min`, `Max`, `LogicalAnd`, `LogicalOr`: bool, int and float arrays,
    - `BitAnd`, `BitOr`, `BitXor`: int arrays only.

    The input range is ``[begin, end)`` where ``end == 0`` (the default) means the input size.
    The results are written to ``[outputBegin, outputBegin + (end - begin))`` of the output
    array, which must have enough elements and must live on the same device as the input. The
    rest of the output array is left untouched. Out-of-bounds ranges or a too-small output
    raise an `IndexError`, partially overlapping input and output views raise a `ValueError`
    (passing the same view as both the input and the output is allowed and works in-place).
    """
    _dispatch_array_function("inclusiveScan", input, output, op, begin, end, outputBegin)


@overload
def exclusiveScan(
    input: _BoolArray,
    output: _MutableBoolArray,
    op: functionals.Plus | functionals.Multiplies | functionals.Min | functionals.Max | functionals.LogicalAnd | functionals.LogicalOr,
    /,
    begin: int = 0,
    end: int = 0,
    outputBegin: int = 0,
) -> None: ...


@overload
def exclusiveScan(
    input: _IntArray,
    output: _MutableIntArray,
    op: functionals.Plus
    | functionals.Multiplies
    | functionals.Min
    | functionals.Max
    | functionals.LogicalAnd
    | functionals.LogicalOr
    | functionals.BitAnd
    | functionals.BitOr
    | functionals.BitXor,
    /,
    begin: int = 0,
    end: int = 0,
    outputBegin: int = 0,
) -> None: ...


@overload
def exclusiveScan(
    input: _FloatArray,
    output: _MutableFloatArray,
    op: functionals.Plus | functionals.Multiplies | functionals.Min | functionals.Max | functionals.LogicalAnd | functionals.LogicalOr,
    /,
    begin: int = 0,
    end: int = 0,
    outputBegin: int = 0,
) -> None: ...


@overload
def exclusiveScan(
    input: _ComplexArray,
    output: _MutableComplexArray,
    op: functionals.Plus | functionals.Multiplies,
    /,
    begin: int = 0,
    end: int = 0,
    outputBegin: int = 0,
) -> None: ...


def exclusiveScan(input: object, output: object, op: object, /, begin: int = 0, end: int = 0, outputBegin: int = 0) -> None:
    """
    Compute an exclusive scan (prefix sum) of an input array into an output array.

    The scan runs in parallel on the device of the arrays (Host or Cuda). Supported containers
    are Array, Vector, ArrayView, VectorView and their const variants (the input may be const,
    the output must be mutable).

    The ``op`` must be an instance of one of the reduction function objects from
    `pytnl.algorithms.functionals`:

    - `Plus`, `Multiplies`: all value types,
    - `Min`, `Max`, `LogicalAnd`, `LogicalOr`: bool, int and float arrays,
    - `BitAnd`, `BitOr`, `BitXor`: int arrays only.

    The first output element is the identity element of the operation, e.g. 0 for `Plus`,
    1 for `Multiplies`, the numeric-limits maximum for `Min`, True for `LogicalAnd` on bool
    arrays and 1 for `LogicalAnd` on int and float arrays.

    The input range is ``[begin, end)`` where ``end == 0`` (the default) means the input size.
    The results are written to ``[outputBegin, outputBegin + (end - begin))`` of the output
    array, which must have enough elements and must live on the same device as the input. The
    rest of the output array is left untouched. Out-of-bounds ranges or a too-small output
    raise an `IndexError`, partially overlapping input and output views raise a `ValueError`
    (passing the same view as both the input and the output is allowed and works in-place).
    """
    _dispatch_array_function("exclusiveScan", input, output, op, begin, end, outputBegin)


@overload
def inplaceInclusiveScan(
    array: _MutableBoolArray,
    op: functionals.Plus | functionals.Multiplies | functionals.Min | functionals.Max | functionals.LogicalAnd | functionals.LogicalOr,
    /,
    begin: int = 0,
    end: int = 0,
) -> None: ...


@overload
def inplaceInclusiveScan(
    array: _MutableIntArray,
    op: functionals.Plus
    | functionals.Multiplies
    | functionals.Min
    | functionals.Max
    | functionals.LogicalAnd
    | functionals.LogicalOr
    | functionals.BitAnd
    | functionals.BitOr
    | functionals.BitXor,
    /,
    begin: int = 0,
    end: int = 0,
) -> None: ...


@overload
def inplaceInclusiveScan(
    array: _MutableFloatArray,
    op: functionals.Plus | functionals.Multiplies | functionals.Min | functionals.Max | functionals.LogicalAnd | functionals.LogicalOr,
    /,
    begin: int = 0,
    end: int = 0,
) -> None: ...


@overload
def inplaceInclusiveScan(
    array: _MutableComplexArray,
    op: functionals.Plus | functionals.Multiplies,
    /,
    begin: int = 0,
    end: int = 0,
) -> None: ...


def inplaceInclusiveScan(array: object, op: object, /, begin: int = 0, end: int = 0) -> None:
    """
    Compute an inclusive scan (prefix sum) of an array in-place.

    The scan runs in parallel on the device of the array (Host or Cuda). Supported containers
    are Array, Vector, ArrayView and VectorView - the array must be mutable, so const views
    are rejected with a `TypeError`.

    The ``op`` must be an instance of one of the reduction function objects from
    `pytnl.algorithms.functionals`:

    - `Plus`, `Multiplies`: all value types,
    - `Min`, `Max`, `LogicalAnd`, `LogicalOr`: bool, int and float arrays,
    - `BitAnd`, `BitOr`, `BitXor`: int arrays only.

    The scanned range is ``[begin, end)`` where ``end == 0`` (the default) means the array
    size. Elements outside the range are left untouched. Out-of-bounds ranges raise an
    `IndexError`.
    """
    _dispatch_array_function("inplaceInclusiveScan", array, op, begin, end)


@overload
def inplaceExclusiveScan(
    array: _MutableBoolArray,
    op: functionals.Plus | functionals.Multiplies | functionals.Min | functionals.Max | functionals.LogicalAnd | functionals.LogicalOr,
    /,
    begin: int = 0,
    end: int = 0,
) -> None: ...


@overload
def inplaceExclusiveScan(
    array: _MutableIntArray,
    op: functionals.Plus
    | functionals.Multiplies
    | functionals.Min
    | functionals.Max
    | functionals.LogicalAnd
    | functionals.LogicalOr
    | functionals.BitAnd
    | functionals.BitOr
    | functionals.BitXor,
    /,
    begin: int = 0,
    end: int = 0,
) -> None: ...


@overload
def inplaceExclusiveScan(
    array: _MutableFloatArray,
    op: functionals.Plus | functionals.Multiplies | functionals.Min | functionals.Max | functionals.LogicalAnd | functionals.LogicalOr,
    /,
    begin: int = 0,
    end: int = 0,
) -> None: ...


@overload
def inplaceExclusiveScan(
    array: _MutableComplexArray,
    op: functionals.Plus | functionals.Multiplies,
    /,
    begin: int = 0,
    end: int = 0,
) -> None: ...


def inplaceExclusiveScan(array: object, op: object, /, begin: int = 0, end: int = 0) -> None:
    """
    Compute an exclusive scan (prefix sum) of an array in-place.

    The scan runs in parallel on the device of the array (Host or Cuda). Supported containers
    are Array, Vector, ArrayView and VectorView - the array must be mutable, so const views
    are rejected with a `TypeError`.

    The ``op`` must be an instance of one of the reduction function objects from
    `pytnl.algorithms.functionals`:

    - `Plus`, `Multiplies`: all value types,
    - `Min`, `Max`, `LogicalAnd`, `LogicalOr`: bool, int and float arrays,
    - `BitAnd`, `BitOr`, `BitXor`: int arrays only.

    The first element of the scanned range is set to the identity element of the operation,
    e.g. 0 for `Plus`, 1 for `Multiplies`, the numeric-limits maximum for `Min`, True for
    `LogicalAnd` on bool arrays and 1 for `LogicalAnd` on int and float arrays.

    The scanned range is ``[begin, end)`` where ``end == 0`` (the default) means the array
    size. Elements outside the range are left untouched. Out-of-bounds ranges raise an
    `IndexError`.
    """
    _dispatch_array_function("inplaceExclusiveScan", array, op, begin, end)


# NOTE: The sorting overloads are grouped by the array value type, like the reduce overloads.
# Sorting requires an ordering of the elements, so only bool, int and float arrays are
# supported - complex arrays have no matching overload and are rejected with a TypeError.
# Float arrays must not contain NaN: comparisons with NaN are always false, so the
# comparators would not induce the strict weak ordering which the sorting algorithms
# (std::sort on Host, CUB merge sort on Cuda) require. The array must be a mutable container
# - const views are rejected with a TypeError. The comparators are restricted to the Less and
# Greater function objects from pytnl.algorithms.functionals, which induce a strict weak
# ordering on NaN-free data - arbitrary Python callables are not supported, because they
# cannot be dispatched to the sorting kernels (especially on CUDA). The TNL default sorter
# is used (STLSort on Host, CUBMergeSort on Cuda) and the sort is not guaranteed to be
# stable. The index-based TNL sort overload taking compare and swap lambdas is not bound,
# because it requires user callbacks.


@overload
def ascendingSort(array: _MutableBoolArray, /) -> None: ...


@overload
def ascendingSort(array: _MutableIntArray, /) -> None: ...


@overload
def ascendingSort(array: _MutableFloatArray, /) -> None: ...


def ascendingSort(array: object, /) -> None:
    """
    Sort an array (or view) in ascending order, in-place.

    The sort runs on the device of the array (Host or Cuda). Supported containers are Array,
    Vector, ArrayView and VectorView - the array must be mutable, so const views are rejected
    with a `TypeError`. Only bool, int and float arrays can be sorted (complex values have
    no ordering). Float arrays must not contain NaN - comparisons with NaN are always false,
    so the comparators would not induce the strict weak ordering required by the sorting
    algorithms and the result would be undefined. The sort is not guaranteed to be stable.
    """
    _dispatch_array_function("ascendingSort", array)


@overload
def descendingSort(array: _MutableBoolArray, /) -> None: ...


@overload
def descendingSort(array: _MutableIntArray, /) -> None: ...


@overload
def descendingSort(array: _MutableFloatArray, /) -> None: ...


def descendingSort(array: object, /) -> None:
    """
    Sort an array (or view) in descending order, in-place.

    The sort runs on the device of the array (Host or Cuda). Supported containers are Array,
    Vector, ArrayView and VectorView - the array must be mutable, so const views are rejected
    with a `TypeError`. Only bool, int and float arrays can be sorted (complex values have
    no ordering). Float arrays must not contain NaN - comparisons with NaN are always false,
    so the comparators would not induce the strict weak ordering required by the sorting
    algorithms and the result would be undefined. The sort is not guaranteed to be stable.
    """
    _dispatch_array_function("descendingSort", array)


@overload
def sort(array: _MutableBoolArray, compare: functionals.Less | functionals.Greater, /) -> None: ...


@overload
def sort(array: _MutableIntArray, compare: functionals.Less | functionals.Greater, /) -> None: ...


@overload
def sort(array: _MutableFloatArray, compare: functionals.Less | functionals.Greater, /) -> None: ...


def sort(array: object, compare: object, /) -> None:
    """
    Sort an array (or view) in-place, using the given comparator function object.

    The sort runs on the device of the array (Host or Cuda). Supported containers are Array,
    Vector, ArrayView and VectorView - the array must be mutable, so const views are rejected
    with a `TypeError`. Only bool, int and float arrays can be sorted (complex values have
    no ordering). Float arrays must not contain NaN - comparisons with NaN are always false,
    so the comparators would not induce the strict weak ordering required by the sorting
    algorithms and the result would be undefined. The sort is not guaranteed to be stable.

    The ``compare`` must be an instance of `Less` or `Greater` from
    `pytnl.algorithms.functionals` - they induce the strict weak ordering which the sorting
    algorithms require. Arbitrary Python callables (lambdas, `operator.lt`, ...) are not
    supported, because they cannot be dispatched to the sorting kernels, especially on CUDA.
    Use `ascendingSort` or `descendingSort` for the common cases.
    """
    _dispatch_array_function("sort", array, compare)


@overload
def isSorted(array: _BoolArray, compare: functionals.Less | functionals.Greater, /) -> bool: ...


@overload
def isSorted(array: _IntArray, compare: functionals.Less | functionals.Greater, /) -> bool: ...


@overload
def isSorted(array: _FloatArray, compare: functionals.Less | functionals.Greater, /) -> bool: ...


def isSorted(array: object, compare: object, /) -> bool:
    """
    Check whether an array (or view) is sorted according to the given comparator function object.

    The check runs in parallel on the device of the array (Host or Cuda). Supported containers
    are Array, Vector, ArrayView, VectorView and their const variants. Only bool, int and
    float arrays can be checked (complex values have no ordering). Float arrays containing
    NaN are not supported meaningfully - comparisons with NaN are always false, so the check
    may report such an array as sorted.

    The ``compare`` must be an instance of `Less` or `Greater` from
    `pytnl.algorithms.functionals`. Empty and single-element arrays are always sorted.
    """
    return cast(bool, _dispatch_array_function("isSorted", array, compare))


@overload
def isAscending(array: _BoolArray, /) -> bool: ...


@overload
def isAscending(array: _IntArray, /) -> bool: ...


@overload
def isAscending(array: _FloatArray, /) -> bool: ...


def isAscending(array: object, /) -> bool:
    """
    Check whether an array (or view) is sorted in ascending order.

    Equivalent to ``isSorted(array, Less())``. The check runs in parallel on the device of
    the array (Host or Cuda). Supported containers are Array, Vector, ArrayView, VectorView
    and their const variants. Only bool, int and float arrays can be checked (complex values
    have no ordering); float arrays containing NaN are not supported meaningfully (see
    `isSorted`). Empty and single-element arrays are always sorted.
    """
    return cast(bool, _dispatch_array_function("isAscending", array))


@overload
def isDescending(array: _BoolArray, /) -> bool: ...


@overload
def isDescending(array: _IntArray, /) -> bool: ...


@overload
def isDescending(array: _FloatArray, /) -> bool: ...


def isDescending(array: object, /) -> bool:
    """
    Check whether an array (or view) is sorted in descending order.

    Equivalent to ``isSorted(array, Greater())``. The check runs in parallel on the device of
    the array (Host or Cuda). Supported containers are Array, Vector, ArrayView, VectorView
    and their const variants. Only bool, int and float arrays can be checked (complex values
    have no ordering); float arrays containing NaN are not supported meaningfully (see
    `isSorted`). Empty and single-element arrays are always sorted.
    """
    return cast(bool, _dispatch_array_function("isDescending", array))
