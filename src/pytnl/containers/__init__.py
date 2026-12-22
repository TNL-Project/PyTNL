from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, cast, overload

import pytnl._containers
import pytnl._meta
import pytnl.devices
from pytnl._meta import DIMS, DT, VT

if TYPE_CHECKING:
    # This is an optional module - at runtime it is lazy-imported in
    # `CPPClassTemplate`, for type checking there must be the import statement.
    import pytnl._containers_cuda as _containers_cuda  # type: ignore[import-not-found, unused-ignore]

__all__ = [
    "Array",
    "ArrayView",
    "DistributedArray",
    "DistributedNDArray",
    "DistributedVector",
    "NDArray",
    "NDArrayIndexer",
    "NDArrayView",
    "StaticVector",
    "Vector",
    "VectorView",
    "acos",
    "acosh",
    "all",
    "any",
    "argAny",
    "argMax",
    "argMin",
    "asin",
    "asinh",
    "atan",
    "atanh",
    "cbrt",
    "cos",
    "cosh",
    "dot",
    "exp",
    "l1Norm",
    "l2Norm",
    "log",
    "log2",
    "log10",
    "lpNorm",
    "max",
    "maxNorm",
    "maximum",
    "min",
    "minimum",
    "pow",
    "product",
    "sign",
    "sin",
    "sinh",
    "sqrt",
    "sum",
    "tan",
    "tanh",
]


class _ArrayMeta(pytnl._meta.CPPClassTemplate):
    _cpp_module = pytnl._containers
    _class_prefix = "Array"
    _template_parameters = (
        ("value_type", type),
        ("device_type", type),
    )
    _device_parameter = "device_type"

    # NOTE: Python's typing `float` type accepts even `int` so the overloads
    # "overlap" and `float` must be carefully ordered last so that pyright
    # selects the first overload in a tie.
    # https://stackoverflow.com/a/62734976

    @overload
    def __getitem__(  # type: ignore[overload-overlap]
        self,
        key: type[bool] | tuple[type[bool], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.Array_bool]: ...

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: type[int] | tuple[type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.Array_int]: ...

    @overload
    def __getitem__(
        self,
        key: type[float] | tuple[type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.Array_float]: ...

    @overload
    def __getitem__(
        self,
        key: type[complex] | tuple[type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.Array_complex]: ...

    @overload
    def __getitem__(  # type: ignore[overload-overlap, no-any-unimported, unused-ignore]
        self,
        key: tuple[type[bool], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.Array_bool]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.Array_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.Array_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.Array_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    def __getitem__(
        self,
        key: type[bool | VT] | tuple[type[bool | VT], type[DT]],
        /,
    ) -> type[Any]:
        if isinstance(key, tuple):
            items = key
        else:
            # make a tuple of arguments, use host as the default device
            items = (key, pytnl.devices.Host)
        return self._get_cpp_class(items)


class Array(metaclass=_ArrayMeta):
    """
    Allows `Array[value_type, device_type]` syntax to resolve to
    the appropriate C++ `Array` class.

    This class provides a Python interface to C++ arrays of a specific value
    type and device type.

    The `device_type` argument is optional and defaults to `pytnl.devices.Host`.

    Examples:
    - `Array[int]` → `_containers.Array_int`
    - `Array[float, devices.Cuda]` → `_containers_cuda.Array_float`
    - `Array[complex, devices.Host]` → `_containers.Array_complex`
    """


class _ArrayViewMeta(pytnl._meta.CPPClassTemplate):
    _cpp_module = pytnl._containers
    _class_prefix = "ArrayView"
    _template_parameters = (
        ("value_type", type),
        ("device_type", type),
    )
    _device_parameter = "device_type"

    # NOTE: Python's typing `float` type accepts even `int` so the overloads
    # "overlap" and `float` must be carefully ordered last so that pyright
    # selects the first overload in a tie.
    # https://stackoverflow.com/a/62734976

    @overload
    def __getitem__(  # type: ignore[overload-overlap]
        self,
        key: type[bool] | tuple[type[bool], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.ArrayView_bool]: ...

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: type[int] | tuple[type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.ArrayView_int]: ...

    @overload
    def __getitem__(
        self,
        key: type[float] | tuple[type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.ArrayView_float]: ...

    @overload
    def __getitem__(
        self,
        key: type[complex] | tuple[type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.ArrayView_complex]: ...

    @overload
    def __getitem__(  # type: ignore[overload-overlap, no-any-unimported, unused-ignore]
        self,
        key: tuple[type[bool], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.ArrayView_bool]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.ArrayView_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.ArrayView_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.ArrayView_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    def __getitem__(
        self,
        key: type[bool | VT] | tuple[type[bool | VT], type[DT]],
        /,
    ) -> type[Any]:
        if isinstance(key, tuple):
            items = key
        else:
            # make a tuple of arguments, use host as the default device
            items = (key, pytnl.devices.Host)
        return self._get_cpp_class(items)


class ArrayView(metaclass=_ArrayViewMeta):
    """
    Allows `ArrayView[value_type, device_type]` syntax to resolve to
    the appropriate C++ `ArrayView` class.

    This class provides a Python interface to C++ array views of a specific
    value type and device type.

    The `device_type` argument is optional and defaults to `pytnl.devices.Host`.

    Examples:
    - `ArrayView[int]` → `_containers.ArrayView_int`
    - `ArrayView[float, devices.Cuda]` → `_containers_cuda.ArrayView_float`
    - `ArrayView[complex, devices.Host]` → `_containers.ArrayView_complex`
    """


class _VectorMeta(pytnl._meta.CPPClassTemplate):
    _cpp_module = pytnl._containers
    _class_prefix = "Vector"
    _template_parameters = (
        ("value_type", type),
        ("device_type", type),
    )
    _device_parameter = "device_type"

    # NOTE: Python's typing `float` type accepts even `int` so the overloads
    # "overlap" and `float` must be carefully ordered last so that pyright
    # selects the first overload in a tie.
    # https://stackoverflow.com/a/62734976

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: type[int] | tuple[type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.Vector_int]: ...

    @overload
    def __getitem__(
        self,
        key: type[float] | tuple[type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.Vector_float]: ...

    @overload
    def __getitem__(
        self,
        key: type[complex] | tuple[type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.Vector_complex]: ...

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.Vector_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.Vector_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.Vector_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    def __getitem__(
        self,
        key: type[VT] | tuple[type[VT], type[DT]],
        /,
    ) -> type[Any]:
        if isinstance(key, tuple):
            items = key
        else:
            # make a tuple of arguments, use host as the default device
            items = (key, pytnl.devices.Host)
        return self._get_cpp_class(items)


class Vector(metaclass=_VectorMeta):
    """
    Allows `Vector[value_type, device_type]` syntax to resolve to
    the appropriate C++ `Vector` class.

    This class provides a Python interface to C++ vectors of a specific value
    type and device type.

    The `device_type` argument is optional and defaults to `pytnl.devices.Host`.

    Examples:
    - `Vector[int]` → `_containers.Vector_int`
    - `Vector[float, devices.Cuda]` → `_containers_cuda.Vector_float`
    - `Vector[complex, devices.Host]` → `_containers.Vector_complex`
    """


class _StaticVectorMeta(pytnl._meta.CPPClassTemplate):
    _cpp_module = pytnl._containers
    _class_prefix = "StaticVector"
    _template_parameters = (
        ("dimension", int),
        ("value_type", type),
    )

    # NOTE: Python's typing `float` type accepts even `int` so the overloads
    # "overlap" and `float` must be carefully ordered last so that pyright
    # selects the first overload in a tie.
    # https://stackoverflow.com/a/62734976

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: tuple[Literal[1], type[int]],
        /,
    ) -> type[pytnl._containers.StaticVector_1_int]: ...

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: tuple[Literal[2], type[int]],
        /,
    ) -> type[pytnl._containers.StaticVector_2_int]: ...

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: tuple[Literal[3], type[int]],
        /,
    ) -> type[pytnl._containers.StaticVector_3_int]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[1], type[float]],
        /,
    ) -> type[pytnl._containers.StaticVector_1_float]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[2], type[float]],
        /,
    ) -> type[pytnl._containers.StaticVector_2_float]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[3], type[float]],
        /,
    ) -> type[pytnl._containers.StaticVector_3_float]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[1], type[complex]],
        /,
    ) -> type[pytnl._containers.StaticVector_1_complex]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[2], type[complex]],
        /,
    ) -> type[pytnl._containers.StaticVector_2_complex]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[3], type[complex]],
        /,
    ) -> type[pytnl._containers.StaticVector_3_complex]: ...

    def __getitem__(
        self,
        key: tuple[DIMS, type[VT]],
        /,
    ) -> type[Any]:
        return self._get_cpp_class(key)


class StaticVector(metaclass=_StaticVectorMeta):
    """
    Allows `StaticVector[dimension, value_type]` syntax to resolve to
    the appropriate C++ `StaticVector` class.

    This class provides a Python interface to C++ static vectors with a fixed
    dimension and value type.

    Examples:
    - `StaticVector[3, float]` → `StaticVector_3_float`
    - `StaticVector[2, int]` → `StaticVector_2_int`
    """


class _VectorViewMeta(pytnl._meta.CPPClassTemplate):
    _cpp_module = pytnl._containers
    _class_prefix = "VectorView"
    _template_parameters = (
        ("value_type", type),
        ("device_type", type),
    )
    _device_parameter = "device_type"

    # NOTE: Python's typing `float` type accepts even `int` so the overloads
    # "overlap" and `float` must be carefully ordered last so that pyright
    # selects the first overload in a tie.
    # https://stackoverflow.com/a/62734976

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: type[int] | tuple[type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.VectorView_int]: ...

    @overload
    def __getitem__(
        self,
        key: type[float] | tuple[type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.VectorView_float]: ...

    @overload
    def __getitem__(
        self,
        key: type[complex] | tuple[type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.VectorView_complex]: ...

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.VectorView_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.VectorView_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.VectorView_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    def __getitem__(
        self,
        key: type[VT] | tuple[type[VT], type[DT]],
        /,
    ) -> type[Any]:
        if isinstance(key, tuple):
            items = key
        else:
            # make a tuple of arguments, use host as the default device
            items = (key, pytnl.devices.Host)
        return self._get_cpp_class(items)


class VectorView(metaclass=_VectorViewMeta):
    """
    Allows `VectorView[value_type, device_type]` syntax to resolve to
    the appropriate C++ `VectorView` class.

    This class provides a Python interface to C++ vector views of a specific
    value type and device type.

    The `device_type` argument is optional and defaults to `pytnl.devices.Host`.

    Examples:
    - `VectorView[int]` → `_containers.VectorView_int`
    - `VectorView[float, devices.Cuda]` → `_containers_cuda.VectorView_float`
    - `VectorView[complex, devices.Host]` → `_containers.VectorView_complex`
    """


class _DistributedArrayMeta(pytnl._meta.CPPClassTemplate):
    _cpp_module = pytnl._containers
    _class_prefix = "DistributedArray"
    _template_parameters = (
        ("value_type", type),
        ("device_type", type),
    )
    _device_parameter = "device_type"

    # NOTE: Python's typing `float` type accepts even `int` so the overloads
    # "overlap" and `float` must be carefully ordered last so that pyright
    # selects the first overload in a tie.
    # https://stackoverflow.com/a/62734976

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: type[int] | tuple[type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedArray_int]: ...

    @overload
    def __getitem__(
        self,
        key: type[float] | tuple[type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedArray_float]: ...

    @overload
    def __getitem__(
        self,
        key: type[complex] | tuple[type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedArray_complex]: ...

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedArray_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedArray_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedArray_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    def __getitem__(
        self,
        key: type[VT] | tuple[type[VT], type[DT]],
        /,
    ) -> type[Any]:
        if isinstance(key, tuple):
            items = key
        else:
            # make a tuple of arguments, use host as the default device
            items = (key, pytnl.devices.Host)
        return self._get_cpp_class(items)


class DistributedArray(metaclass=_DistributedArrayMeta):
    """
    Allows `DistributedArray[value_type, device_type]` syntax to resolve to
    the appropriate C++ `DistributedArray` class.

    This class provides a Python interface to C++ distributed arrays (1D arrays
    split across MPI ranks) of a specific value type and device type.

    The `device_type` argument is optional and defaults to `pytnl.devices.Host`.

    Examples:
    - `DistributedArray[int]` → `_containers.DistributedArray_int`
    - `DistributedArray[float, devices.Cuda]` → `_containers_cuda.DistributedArray_float`
    - `DistributedArray[complex, devices.Host]` → `_containers.DistributedArray_complex`
    """


class _DistributedVectorMeta(pytnl._meta.CPPClassTemplate):
    _cpp_module = pytnl._containers
    _class_prefix = "DistributedVector"
    _template_parameters = (
        ("value_type", type),
        ("device_type", type),
    )
    _device_parameter = "device_type"

    # NOTE: Python's typing `float` type accepts even `int` so the overloads
    # "overlap" and `float` must be carefully ordered last so that pyright
    # selects the first overload in a tie.
    # https://stackoverflow.com/a/62734976

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: type[int] | tuple[type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedVector_int]: ...

    @overload
    def __getitem__(
        self,
        key: type[float] | tuple[type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedVector_float]: ...

    @overload
    def __getitem__(
        self,
        key: type[complex] | tuple[type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedVector_complex]: ...

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedVector_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedVector_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedVector_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    def __getitem__(
        self,
        key: type[VT] | tuple[type[VT], type[DT]],
        /,
    ) -> type[Any]:
        if isinstance(key, tuple):
            items = key
        else:
            # make a tuple of arguments, use host as the default device
            items = (key, pytnl.devices.Host)
        return self._get_cpp_class(items)


class DistributedVector(metaclass=_DistributedVectorMeta):
    """
    Allows `DistributedVector[value_type, device_type]` syntax to resolve to
    the appropriate C++ `DistributedVector` class.

    This class provides a Python interface to C++ distributed vectors (1D
    vectors split across MPI ranks) of a specific value type and device type.
    In addition to the `DistributedArray` interface, it supports in-place
    arithmetic operators (`+=`, `-=`, `*=`, `/=`, and `%=` for integral types).

    The `device_type` argument is optional and defaults to `pytnl.devices.Host`.

    Examples:
    - `DistributedVector[int]` → `_containers.DistributedVector_int`
    - `DistributedVector[float, devices.Cuda]` → `_containers_cuda.DistributedVector_float`
    - `DistributedVector[complex, devices.Host]` → `_containers.DistributedVector_complex`
    """


class _NDArrayMeta(pytnl._meta.CPPClassTemplate):
    _cpp_module = pytnl._containers
    _class_prefix = "NDArray"
    _template_parameters = (
        ("dimension", int),
        ("value_type", type),
        ("device_type", type),
    )
    _device_parameter = "device_type"

    # NOTE: Python's typing `float` type accepts even `int` so the overloads
    # "overlap" and `float` must be carefully ordered last so that pyright
    # selects the first overload in a tie.
    # https://stackoverflow.com/a/62734976

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: tuple[Literal[1], type[int]] | tuple[Literal[1], type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArray_1_int]: ...

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: tuple[Literal[2], type[int]] | tuple[Literal[2], type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArray_2_int]: ...

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: tuple[Literal[3], type[int]] | tuple[Literal[3], type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArray_3_int]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[1], type[float]] | tuple[Literal[1], type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArray_1_float]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[2], type[float]] | tuple[Literal[2], type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArray_2_float]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[3], type[float]] | tuple[Literal[3], type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArray_3_float]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[1], type[complex]] | tuple[Literal[1], type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArray_1_complex]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[2], type[complex]] | tuple[Literal[2], type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArray_2_complex]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[3], type[complex]] | tuple[Literal[3], type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArray_3_complex]: ...

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[1], type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArray_1_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[2], type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArray_2_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[3], type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArray_3_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[1], type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArray_1_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[2], type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArray_2_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[3], type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArray_3_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[1], type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArray_1_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[2], type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArray_2_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[3], type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArray_3_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    def __getitem__(
        self,
        key: tuple[DIMS, type[VT]] | tuple[DIMS, type[VT], type[DT]],
        /,
    ) -> type[Any]:
        if len(key) == 2:
            # use host as the default device
            key = (*key, pytnl.devices.Host)
        return self._get_cpp_class(key)


class NDArray(metaclass=_NDArrayMeta):
    """
    Allows `NDArray[dimension, value_type, device_type]` syntax to resolve to
    the appropriate C++ `NDArray` class.

    This class provides a Python interface to C++ N-dimensional arrays of a
    specific dimension, value type, and device type.

    The `device_type` argument is optional and defaults to `pytnl.devices.Host`.

    Examples:
    - `NDArray[3, float]` → `_containers.NDArray_3_float`
    - `NDArray[2, int, devices.Cuda]` → `_containers_cuda.NDArray_2_int`
    - `NDArray[2, float, devices.Host]` → `_containers.NDArray_2_float`
    """


class _NDArrayViewMeta(pytnl._meta.CPPClassTemplate):
    _cpp_module = pytnl._containers
    _class_prefix = "NDArrayView"
    _template_parameters = (
        ("dimension", int),
        ("value_type", type),
        ("device_type", type),
    )
    _device_parameter = "device_type"

    # NOTE: Python's typing `float` type accepts even `int` so the overloads
    # "overlap" and `float` must be carefully ordered last so that pyright
    # selects the first overload in a tie.
    # https://stackoverflow.com/a/62734976

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: tuple[Literal[1], type[int]] | tuple[Literal[1], type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArrayView_1_int]: ...

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: tuple[Literal[2], type[int]] | tuple[Literal[2], type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArrayView_2_int]: ...

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: tuple[Literal[3], type[int]] | tuple[Literal[3], type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArrayView_3_int]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[1], type[float]] | tuple[Literal[1], type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArrayView_1_float]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[2], type[float]] | tuple[Literal[2], type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArrayView_2_float]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[3], type[float]] | tuple[Literal[3], type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArrayView_3_float]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[1], type[complex]] | tuple[Literal[1], type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArrayView_1_complex]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[2], type[complex]] | tuple[Literal[2], type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArrayView_2_complex]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[3], type[complex]] | tuple[Literal[3], type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.NDArrayView_3_complex]: ...

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[1], type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArrayView_1_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[2], type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArrayView_2_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[3], type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArrayView_3_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[1], type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArrayView_1_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[2], type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArrayView_2_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[3], type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArrayView_3_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[1], type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArrayView_1_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[2], type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArrayView_2_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[3], type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.NDArrayView_3_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    def __getitem__(
        self,
        key: tuple[DIMS, type[VT]] | tuple[DIMS, type[VT], type[DT]],
        /,
    ) -> type[Any]:
        if len(key) == 2:
            # use host as the default device
            key = (*key, pytnl.devices.Host)
        return self._get_cpp_class(key)


class NDArrayView(metaclass=_NDArrayViewMeta):
    """
    Allows `NDArrayView[dimension, value_type, device_type]` syntax to resolve to
    the appropriate C++ `NDArrayView` class.

    This class provides a Python interface to C++ N-dimensional array views of a
    specific dimension, value type, and device type.

    The `device_type` argument is optional and defaults to `pytnl.devices.Host`.

    Examples:
    - `NDArrayView[3, float]` → `_containers.NDArrayView_3_float`
    - `NDArrayView[2, int, devices.Cuda]` → `_containers_cuda.NDArrayView_2_int`
    - `NDArrayView[2, float, devices.Host]` → `_containers.NDArrayView_2_float`
    """


class _NDArrayIndexerMeta(pytnl._meta.CPPClassTemplate):
    _cpp_module = pytnl._containers
    _class_prefix = "NDArrayIndexer"
    _template_parameters = (("dimension", int),)

    @overload
    def __getitem__(
        self,
        key: Literal[1],
        /,
    ) -> type[pytnl._containers.NDArrayIndexer_1]: ...

    @overload
    def __getitem__(
        self,
        key: Literal[2],
        /,
    ) -> type[pytnl._containers.NDArrayIndexer_2]: ...

    @overload
    def __getitem__(
        self,
        key: Literal[3],
        /,
    ) -> type[pytnl._containers.NDArrayIndexer_3]: ...

    def __getitem__(
        self,
        key: DIMS,
        /,
    ) -> type[Any]:
        items = (key,)
        return self._get_cpp_class(items)


class NDArrayIndexer(metaclass=_NDArrayIndexerMeta):
    """
    Allows `NDArrayIndexer[dimension]` syntax to resolve to
    the appropriate C++ `NDArrayIndexer` class.

    This class provides a Python interface to C++ indexers for N-dimensional
    arrays with a fixed dimension.

    Examples:
    - `NDArrayIndexer[1]` → `NDArrayIndexer_1`
    - `NDArrayIndexer[2]` → `NDArrayIndexer_2`
    """


class _DistributedNDArrayMeta(pytnl._meta.CPPClassTemplate):
    _cpp_module = pytnl._containers
    _class_prefix = "DistributedNDArray"
    _template_parameters = (
        ("dimension", int),
        ("value_type", type),
        ("device_type", type),
    )
    _device_parameter = "device_type"

    # NOTE: Python's typing `float` type accepts even `int` so the overloads
    # "overlap" and `float` must be carefully ordered last so that pyright
    # selects the first overload in a tie.
    # https://stackoverflow.com/a/62734976

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: tuple[Literal[1], type[int]] | tuple[Literal[1], type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedNDArray_1_int]: ...

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: tuple[Literal[2], type[int]] | tuple[Literal[2], type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedNDArray_2_int]: ...

    @overload
    def __getitem__(  # pyright: ignore[reportOverlappingOverload]
        self,
        key: tuple[Literal[3], type[int]] | tuple[Literal[3], type[int], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedNDArray_3_int]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[1], type[float]] | tuple[Literal[1], type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedNDArray_1_float]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[2], type[float]] | tuple[Literal[2], type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedNDArray_2_float]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[3], type[float]] | tuple[Literal[3], type[float], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedNDArray_3_float]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[1], type[complex]] | tuple[Literal[1], type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedNDArray_1_complex]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[2], type[complex]] | tuple[Literal[2], type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedNDArray_2_complex]: ...

    @overload
    def __getitem__(
        self,
        key: tuple[Literal[3], type[complex]] | tuple[Literal[3], type[complex], type[pytnl.devices.Host]],
        /,
    ) -> type[pytnl._containers.DistributedNDArray_3_complex]: ...

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[1], type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedNDArray_1_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[2], type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedNDArray_2_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[3], type[int], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedNDArray_3_int]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[1], type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedNDArray_1_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[2], type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedNDArray_2_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[3], type[float], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedNDArray_3_float]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[1], type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedNDArray_1_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[2], type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedNDArray_2_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    @overload
    def __getitem__(  # type: ignore[no-any-unimported, unused-ignore]
        self,
        key: tuple[Literal[3], type[complex], type[pytnl.devices.Cuda]],
        /,
    ) -> type[_containers_cuda.DistributedNDArray_3_complex]: ...  # pyright: ignore[reportUnknownMemberType]

    def __getitem__(
        self,
        key: tuple[DIMS, type[VT]] | tuple[DIMS, type[VT], type[DT]],
        /,
    ) -> type[Any]:
        if len(key) == 2:
            # use host as the default device
            key = (*key, pytnl.devices.Host)
        return self._get_cpp_class(key)


class DistributedNDArray(metaclass=_DistributedNDArrayMeta):
    """
    Allows `DistributedNDArray[dimension, value_type, device_type]` syntax to resolve to
    the appropriate C++ `NDArray` class.

    This class provides a Python interface to C++ distributed N-dimensional
    arrays of a specific dimension, value type, and device type.

    Examples:
    - `DistributedNDArray[3, float]` → `_containers.DistributedNDArray_3_float`
    - `DistributedNDArray[2, int, devices.Cuda]` → `_containers_cuda.DistributedNDArray_2_int`
    - `DistributedNDArray[2, float, devices.Host]` → `_containers.DistributedNDArray_2_float`
    """


# Vector functions dispatched to the Host or CUDA module according to the module of the vector argument.


# CUDA vectors are matched structurally to avoid referring to the optional CUDA module in public
# annotations: host-only type checking does not resolve that module. The `__cuda_array_interface__`
# property restricts matching to CUDA-visible types, the mutable element accessors make the value
# type invariant so that int/float/complex vectors remain distinct, and `__neg__` restricts matching
# to owning vector classes (excluding arrays, views, and distributed vectors).
class _CudaIntVector(Protocol):
    @property
    def __cuda_array_interface__(self) -> object: ...
    def getElement(self, i: int) -> int: ...
    def setElement(self, i: int, value: int) -> None: ...
    def __neg__(self) -> Self: ...


class _CudaFloatVector(Protocol):
    @property
    def __cuda_array_interface__(self) -> object: ...
    def getElement(self, i: int) -> float: ...
    def setElement(self, i: int, value: float) -> None: ...
    def __neg__(self) -> Self: ...


class _CudaComplexVector(Protocol):
    @property
    def __cuda_array_interface__(self) -> object: ...
    def getElement(self, i: int) -> complex: ...
    def setElement(self, i: int, value: complex) -> None: ...
    def __neg__(self) -> Self: ...


type _IntVector = pytnl._containers.Vector_int | _CudaIntVector
type _FloatVector = pytnl._containers.Vector_float | _CudaFloatVector
type _ComplexVector = pytnl._containers.Vector_complex | _CudaComplexVector
type _RealVector = _IntVector | _FloatVector
type _ScalarVector = _RealVector | _ComplexVector


def _dispatch_vector_function(name: str, *args: object) -> object:
    """Dispatch a vector function to the Host or CUDA module according to the vector argument."""
    module: object
    for arg in args:
        module_name = type(arg).__module__
        if module_name == pytnl._containers.__name__:
            module = pytnl._containers
            break
        if module_name == f"{pytnl._containers.__name__}_cuda":
            module = importlib.import_module(module_name)
            break
    else:
        arg_types = ", ".join(type(arg).__name__ for arg in args)
        raise TypeError(f"No supported vector argument for '{name}': ({arg_types})")
    function = cast(Callable[..., object], getattr(module, name))
    return function(*args)


@overload
def minimum(arg0: pytnl._containers.Vector_int, arg1: pytnl._containers.Vector_int, /) -> pytnl._containers.Vector_int: ...


@overload
def minimum(arg0: pytnl._containers.Vector_float, arg1: pytnl._containers.Vector_float, /) -> pytnl._containers.Vector_float: ...


@overload
def minimum(arg0: pytnl._containers.Vector_int, arg1: int, /) -> pytnl._containers.Vector_int: ...


@overload
def minimum(arg0: pytnl._containers.Vector_float, arg1: float, /) -> pytnl._containers.Vector_float: ...


@overload
def minimum(arg0: int, arg1: pytnl._containers.Vector_int, /) -> pytnl._containers.Vector_int: ...


@overload
def minimum(arg0: float, arg1: pytnl._containers.Vector_float, /) -> pytnl._containers.Vector_float: ...


@overload
def minimum[T: _CudaIntVector](arg0: T, arg1: T, /) -> T: ...


@overload
def minimum[T: _CudaFloatVector](arg0: T, arg1: T, /) -> T: ...


@overload
def minimum[T: _CudaIntVector](arg0: T, arg1: int, /) -> T: ...


@overload
def minimum[T: _CudaFloatVector](arg0: T, arg1: float, /) -> T: ...


@overload
def minimum[T: _CudaIntVector](arg0: int, arg1: T, /) -> T: ...


@overload
def minimum[T: _CudaFloatVector](arg0: float, arg1: T, /) -> T: ...


def minimum(arg0: object, arg1: object, /) -> object:
    """Return the element-wise minimum of two vectors or a vector and a scalar (real vector types only)."""
    return _dispatch_vector_function("minimum", arg0, arg1)


@overload
def maximum(arg0: pytnl._containers.Vector_int, arg1: pytnl._containers.Vector_int, /) -> pytnl._containers.Vector_int: ...


@overload
def maximum(arg0: pytnl._containers.Vector_float, arg1: pytnl._containers.Vector_float, /) -> pytnl._containers.Vector_float: ...


@overload
def maximum(arg0: pytnl._containers.Vector_int, arg1: int, /) -> pytnl._containers.Vector_int: ...


@overload
def maximum(arg0: pytnl._containers.Vector_float, arg1: float, /) -> pytnl._containers.Vector_float: ...


@overload
def maximum(arg0: int, arg1: pytnl._containers.Vector_int, /) -> pytnl._containers.Vector_int: ...


@overload
def maximum(arg0: float, arg1: pytnl._containers.Vector_float, /) -> pytnl._containers.Vector_float: ...


@overload
def maximum[T: _CudaIntVector](arg0: T, arg1: T, /) -> T: ...


@overload
def maximum[T: _CudaFloatVector](arg0: T, arg1: T, /) -> T: ...


@overload
def maximum[T: _CudaIntVector](arg0: T, arg1: int, /) -> T: ...


@overload
def maximum[T: _CudaFloatVector](arg0: T, arg1: float, /) -> T: ...


@overload
def maximum[T: _CudaIntVector](arg0: int, arg1: T, /) -> T: ...


@overload
def maximum[T: _CudaFloatVector](arg0: float, arg1: T, /) -> T: ...


def maximum(arg0: object, arg1: object, /) -> object:
    """Return the element-wise maximum of two vectors or a vector and a scalar (real vector types only)."""
    return _dispatch_vector_function("maximum", arg0, arg1)


def sign[T: _RealVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("sign", arg))


@overload
def min(arg: _IntVector, /) -> int: ...


@overload
def min(arg: _FloatVector, /) -> float: ...


def min(arg: _RealVector, /) -> int | float:
    """Return the minimum element. On an empty vector, returns the TNL numeric-limit identity (max value)."""
    return cast(int | float, _dispatch_vector_function("min", arg))


@overload
def max(arg: _IntVector, /) -> int: ...


@overload
def max(arg: _FloatVector, /) -> float: ...


def max(arg: _RealVector, /) -> int | float:
    """Return the maximum element. On an empty vector, returns the TNL numeric-limit identity (lowest value)."""
    return cast(int | float, _dispatch_vector_function("max", arg))


@overload
def argMin(arg: _IntVector, /) -> tuple[int, int]: ...


@overload
def argMin(arg: _FloatVector, /) -> tuple[float, int]: ...


def argMin(arg: _RealVector, /) -> tuple[int, int] | tuple[float, int]:
    """Return the (value, index) pair of the minimum element. On an empty vector, returns (numeric-limit identity, 0)."""
    return cast(tuple[int, int] | tuple[float, int], _dispatch_vector_function("argMin", arg))


@overload
def argMax(arg: _IntVector, /) -> tuple[int, int]: ...


@overload
def argMax(arg: _FloatVector, /) -> tuple[float, int]: ...


def argMax(arg: _RealVector, /) -> tuple[int, int] | tuple[float, int]:
    """Return the (value, index) pair of the maximum element. On an empty vector, returns (numeric-limit identity, 0)."""
    return cast(tuple[int, int] | tuple[float, int], _dispatch_vector_function("argMax", arg))


def all(arg: _RealVector, /) -> bool:
    """Return True if all elements are nonzero. An empty vector returns True (TNL identity)."""
    return cast(bool, _dispatch_vector_function("all", arg))


def any(arg: _RealVector, /) -> bool:
    """Return True if any element is nonzero. An empty vector returns False (TNL identity)."""
    return cast(bool, _dispatch_vector_function("any", arg))


def argAny(arg: _RealVector, /) -> tuple[bool, int]:
    """Return (found, index) for the first nonzero element. On an empty vector, returns (False, 0)."""
    return cast(tuple[bool, int], _dispatch_vector_function("argAny", arg))


def sin[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("sin", arg))


def cos[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("cos", arg))


def tan[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("tan", arg))


def asin[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("asin", arg))


def acos[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("acos", arg))


def atan[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("atan", arg))


def sinh[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("sinh", arg))


def cosh[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("cosh", arg))


def tanh[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("tanh", arg))


def asinh[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("asinh", arg))


def acosh[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("acosh", arg))


def atanh[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("atanh", arg))


def exp[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("exp", arg))


def log[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("log", arg))


def log10[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("log10", arg))


def log2[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("log2", arg))


def sqrt[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("sqrt", arg))


def cbrt[T: _FloatVector](arg: T, /) -> T:
    return cast(T, _dispatch_vector_function("cbrt", arg))


def pow[T: _FloatVector](arg0: T, arg1: float, /) -> T:
    return cast(T, _dispatch_vector_function("pow", arg0, arg1))


@overload
def sum(arg: _IntVector, /) -> int: ...


@overload
def sum(arg: _FloatVector, /) -> float: ...


@overload
def sum(arg: _ComplexVector, /) -> complex: ...


def sum(arg: _ScalarVector, /) -> int | float | complex:
    """Return the sum of elements (0 for an empty vector)."""
    return cast(int | float | complex, _dispatch_vector_function("sum", arg))


@overload
def product(arg: _IntVector, /) -> int: ...


@overload
def product(arg: _FloatVector, /) -> float: ...


@overload
def product(arg: _ComplexVector, /) -> complex: ...


def product(arg: _ScalarVector, /) -> int | float | complex:
    """Return the product of elements (1 for an empty vector)."""
    return cast(int | float | complex, _dispatch_vector_function("product", arg))


@overload
def dot(arg0: pytnl._containers.Vector_int, arg1: pytnl._containers.Vector_int, /) -> int: ...


@overload
def dot(arg0: pytnl._containers.Vector_float, arg1: pytnl._containers.Vector_float, /) -> float: ...


@overload
def dot(arg0: pytnl._containers.Vector_complex, arg1: pytnl._containers.Vector_complex, /) -> complex: ...


@overload
def dot(arg0: _CudaIntVector, arg1: _CudaIntVector, /) -> int: ...


@overload
def dot(arg0: _CudaFloatVector, arg1: _CudaFloatVector, /) -> float: ...


@overload
def dot(arg0: _CudaComplexVector, arg1: _CudaComplexVector, /) -> complex: ...


def dot(arg0: object, arg1: object, /) -> object:
    """Return the scalar product of two vectors; for complex vectors it is Hermitian. Empty vectors give zero."""
    return _dispatch_vector_function("dot", arg0, arg1)


@overload
def maxNorm(arg: _IntVector, /) -> int: ...


@overload
def maxNorm(arg: _FloatVector, /) -> float: ...


@overload
def maxNorm(arg: _ComplexVector, /) -> float: ...


def maxNorm(arg: _ScalarVector, /) -> int | float:
    """Return the maximum absolute value. An empty vector returns TNL's numeric_limits::lowest() identity, not zero."""
    return cast(int | float, _dispatch_vector_function("maxNorm", arg))


@overload
def l1Norm(arg: _IntVector, /) -> int: ...


@overload
def l1Norm(arg: _FloatVector, /) -> float: ...


@overload
def l1Norm(arg: _ComplexVector, /) -> float: ...


def l1Norm(arg: _ScalarVector, /) -> int | float:
    """Return the l1 norm (0 for an empty vector)."""
    return cast(int | float, _dispatch_vector_function("l1Norm", arg))


def l2Norm(arg: _ScalarVector, /) -> float:
    """Return the l2 norm (0 for an empty vector)."""
    return cast(float, _dispatch_vector_function("l2Norm", arg))


def lpNorm(arg0: _ScalarVector, arg1: float, /) -> float:
    """Return the lp norm (0 for an empty vector and finite p > 0)."""
    return cast(float, _dispatch_vector_function("lpNorm", arg0, arg1))
