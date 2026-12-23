# mypy: disable-error-code="import-not-found, no-any-unimported, no-untyped-call, unused-ignore"
# pyright: standard
# pyright: reportMissingImports=information
# pyright: reportIndexIssue=none

import sys
from collections.abc import Callable, Collection
from typing import TYPE_CHECKING, TypeVar, cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

import pytnl.algorithms
import pytnl.containers
from pytnl.algorithms import functionals

if TYPE_CHECKING:
    import pytnl._containers_cuda as _containers_cuda
else:
    _containers_cuda = pytest.importorskip("pytnl._containers_cuda")
    pytest.importorskip("pytnl._algorithms_cuda")

# ----------------------
# Configuration
# ----------------------

# Mark all tests in this module
pytestmark = pytest.mark.cuda

# Type variables constraining the owning container types (bool arrays have no Vector variant)
A = TypeVar(
    "A",
    _containers_cuda.Array_bool,
    _containers_cuda.Array_int,
    _containers_cuda.Array_float,
    _containers_cuda.Array_complex,
    _containers_cuda.Vector_int,
    _containers_cuda.Vector_float,
    _containers_cuda.Vector_complex,
)
Areal = TypeVar(
    "Areal",
    _containers_cuda.Array_bool,
    _containers_cuda.Array_int,
    _containers_cuda.Array_float,
    _containers_cuda.Vector_int,
    _containers_cuda.Vector_float,
)
Aint = TypeVar(
    "Aint",
    _containers_cuda.Array_int,
    _containers_cuda.Vector_int,
)

# Owning container types to test, grouped by value type
owning_bool_types: list[type[object]] = [_containers_cuda.Array_bool]
owning_int_types: list[type[object]] = [_containers_cuda.Array_int, _containers_cuda.Vector_int]
owning_float_types: list[type[object]] = [_containers_cuda.Array_float, _containers_cuda.Vector_float]
owning_complex_types: list[type[object]] = [_containers_cuda.Array_complex, _containers_cuda.Vector_complex]

# Variants of a container to test: the owning object, its mutable view and its const view
variants = ["self", "view", "const_view"]


def pairs(owning_types: list[type[object]]) -> list[tuple[type[object], str]]:
    return [(t, v) for t in owning_types for v in variants]


scalar_pairs = pairs(owning_bool_types + owning_int_types + owning_float_types + owning_complex_types)
real_pairs = pairs(owning_bool_types + owning_int_types + owning_float_types)
int_pairs = pairs(owning_int_types)
complex_pairs = pairs(owning_complex_types)


# ----------------------
# Helper Functions
# ----------------------


def create_container(data: Collection[int | float | complex], container_type: type[A]) -> A:
    """Create a container of the given type from a list of values."""
    c = container_type(len(data))
    for i, val in enumerate(data):
        c[i] = val  # type: ignore[assignment, call-overload]
    return c


def call_unchecked(func: Callable[..., object], *args: object) -> object:
    """Call an algorithms function while bypassing static type checking of the call."""
    return func(*args)


def value_type(container_type: type[object]) -> type[int | float | complex | bool]:
    vt = getattr(container_type, "ValueType")
    return cast(type[int | float | complex | bool], vt)


def real_elements(elements: list[int | float | complex | bool]) -> list[int | float]:
    """Narrow the element list to real values for comparisons with min/max/all/any."""
    return cast(list[int | float], elements)


def int_elements(elements: list[int | float | complex | bool]) -> list[int]:
    """Narrow the element list to int values for bitwise comparisons."""
    return cast(list[int], elements)


def as_variant(container: A, variant: str) -> object:
    """Return the container, its mutable view or its const view."""
    if variant == "view":
        return container.getView()
    if variant == "const_view":
        return container.getConstView()
    return container


# ----------------------
# Hypothesis Strategies
# ----------------------


@st.composite
def complex_numbers(draw: st.DrawFn) -> complex:
    # avoid too small/large exponents
    real: float | None = None
    while real is None or 0 < abs(real) < 1e-30:
        real = draw(st.floats(allow_nan=False, allow_infinity=False, min_value=-1e7, max_value=1e7))
    imag: float | None = None
    while imag is None or 0 < abs(imag) < 1e-30:
        imag = draw(st.floats(allow_nan=False, allow_infinity=False, min_value=-1e7, max_value=1e7))
    return complex(real, imag)


@st.composite
def bounded_complex_numbers(draw: st.DrawFn, max_abs: float) -> complex:
    """Generate a complex number with both components bounded by the given magnitude."""
    real = draw(st.floats(min_value=-max_abs, max_value=max_abs, allow_nan=False, allow_infinity=False))
    imag = draw(st.floats(min_value=-max_abs, max_value=max_abs, allow_nan=False, allow_infinity=False))
    return complex(real, imag)


def element_strategy(container_type: type[object]) -> st.SearchStrategy[int | float | complex | bool]:
    """Return an appropriate data strategy for the given container type."""
    if value_type(container_type) is bool:
        return st.booleans()
    if value_type(container_type) is int:
        return st.integers(min_value=-(2**31), max_value=2**31)
    if value_type(container_type) is float:
        return st.floats(allow_nan=False, allow_infinity=False)
    return complex_numbers()


def bounded_element_strategy(container_type: type[object], max_abs: float) -> st.SearchStrategy[int | float | complex | bool]:
    """Return a bounded data strategy, to keep sums and products well within the numeric limits."""
    if value_type(container_type) is bool:
        return st.booleans()
    if value_type(container_type) is int:
        return st.integers(min_value=-int(max_abs), max_value=int(max_abs))
    if value_type(container_type) is float:
        return st.floats(min_value=-max_abs, max_value=max_abs, allow_nan=False, allow_infinity=False)
    return bounded_complex_numbers(max_abs)


@st.composite
def container_strategy(
    draw: st.DrawFn,
    container_type: type[A],
    variant: str,
    min_size: int = 0,
    max_abs: float | None = None,
) -> tuple[A, list[int | float | complex | bool], A]:
    """Generate a container of the given type and variant, together with the input data.

    For the "view" and "const_view" variants the returned object is typed as the owning
    container type even though it is a view at runtime - all reduce overloads accept both.
    The owning container is returned as the third tuple element and must be kept alive
    as long as the view is used, because views do not keep their owner alive.
    """
    if max_abs is None:
        data = draw(st.lists(element_strategy(container_type), min_size=min_size, max_size=20))
    else:
        data = draw(st.lists(bounded_element_strategy(container_type, max_abs), min_size=min_size, max_size=20))
    container = create_container(data, container_type)
    if variant == "view":
        return cast(A, cast(object, container.getView())), data, container
    if variant == "const_view":
        return cast(A, cast(object, container.getConstView())), data, container
    return container, data, container


# ----------------------
# Reduce: Plus and Multiplies (all value types)
# ----------------------


@pytest.mark.parametrize("owning_type, variant", scalar_pairs)
@given(data=st.data())
def test_reduce_plus(owning_type: type[A], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant, min_size=1, max_abs=10.0))
    result = pytnl.algorithms.reduce(c, functionals.Plus())
    expected = sum(elements)
    if value_type(owning_type) is complex:
        assert result == pytest.approx(expected)
    elif value_type(owning_type) is float:
        assert result == pytest.approx(expected)
    else:
        # int and bool arrays reduce to int (bool values are promoted by C++ operator+)
        assert result == expected


@pytest.mark.parametrize("owning_type, variant", scalar_pairs)
@given(data=st.data())
def test_reduce_multiplies(owning_type: type[A], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant, min_size=1, max_abs=2.0))
    result = pytnl.algorithms.reduce(c, functionals.Multiplies())
    expected: int | float | complex = 1
    for x in elements:
        expected = expected * x
    if value_type(owning_type) is complex:
        assert result == pytest.approx(expected)
    elif value_type(owning_type) is float:
        assert result == pytest.approx(expected)
    else:
        assert result == expected


# ----------------------
# Reduce: Min and Max (real value types)
# ----------------------


@pytest.mark.parametrize("owning_type, variant", real_pairs)
@given(data=st.data())
def test_reduce_min_max(owning_type: type[Areal], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant, min_size=1))
    reals = real_elements(elements)
    assert pytnl.algorithms.reduce(c, functionals.Min()) == min(reals)
    assert pytnl.algorithms.reduce(c, functionals.Max()) == max(reals)


# ----------------------
# Reduce: LogicalAnd and LogicalOr (real value types)
# ----------------------


@pytest.mark.parametrize("owning_type, variant", real_pairs)
@given(data=st.data())
def test_reduce_logical(owning_type: type[Areal], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant))
    assert pytnl.algorithms.reduce(c, functionals.LogicalAnd()) is all(x != 0 for x in elements)
    assert pytnl.algorithms.reduce(c, functionals.LogicalOr()) is any(x != 0 for x in elements)


# ----------------------
# Reduce: bitwise operations (int value type only)
# ----------------------


@pytest.mark.parametrize("owning_type, variant", int_pairs)
@given(data=st.data())
def test_reduce_bitwise(owning_type: type[Aint], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant, min_size=1, max_abs=2**31))
    expected_and = ~0
    expected_or = 0
    expected_xor = 0
    for x in int_elements(elements):
        expected_and &= x
        expected_or |= x
        expected_xor ^= x
    assert pytnl.algorithms.reduce(c, functionals.BitAnd()) == expected_and
    assert pytnl.algorithms.reduce(c, functionals.BitOr()) == expected_or
    assert pytnl.algorithms.reduce(c, functionals.BitXor()) == expected_xor


# ----------------------
# ReduceWithArgument: MinWithArg and MaxWithArg (real value types)
# ----------------------


@pytest.mark.parametrize("owning_type, variant", real_pairs)
@given(data=st.data())
def test_reduce_with_argument_min_max(owning_type: type[Areal], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant, min_size=1))
    reals = real_elements(elements)
    expected_min = min(reals)
    expected_max = max(reals)
    assert pytnl.algorithms.reduceWithArgument(c, functionals.MinWithArg()) == (expected_min, reals.index(expected_min))
    assert pytnl.algorithms.reduceWithArgument(c, functionals.MaxWithArg()) == (expected_max, reals.index(expected_max))


# ----------------------
# ReduceWithArgument: AnyWithArg (real value types)
# ----------------------


@pytest.mark.parametrize("owning_type, variant", real_pairs)
@given(data=st.data())
def test_reduce_with_argument_any(owning_type: type[Areal], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant))
    found, index = pytnl.algorithms.reduceWithArgument(c, functionals.AnyWithArg())
    first_nonzero = next((i for i, x in enumerate(elements) if x != 0), None)
    if first_nonzero is not None:
        assert found is True
        assert index == first_nonzero
    else:
        assert found is False


# ----------------------
# Result types
# ----------------------


def test_result_types() -> None:
    b = create_container([True, False, True], _containers_cuda.Array_bool)
    i = create_container([1, 2, 3], _containers_cuda.Vector_int)
    f = create_container([1.5, 2.5], _containers_cuda.Vector_float)
    c = create_container([1j, 2j], _containers_cuda.Vector_complex)
    assert isinstance(pytnl.algorithms.reduce(b, functionals.Min()), bool)
    assert isinstance(pytnl.algorithms.reduce(b, functionals.Plus()), int)
    assert isinstance(pytnl.algorithms.reduce(i, functionals.Plus()), int)
    assert isinstance(pytnl.algorithms.reduce(i, functionals.LogicalAnd()), bool)
    assert isinstance(pytnl.algorithms.reduce(f, functionals.Plus()), float)
    assert isinstance(pytnl.algorithms.reduce(f, functionals.LogicalOr()), bool)
    assert isinstance(pytnl.algorithms.reduce(c, functionals.Plus()), complex)
    result = pytnl.algorithms.reduceWithArgument(i, functionals.MinWithArg())
    assert isinstance(result, tuple)
    assert isinstance(result[0], int)
    assert isinstance(result[1], int)
    found, index = pytnl.algorithms.reduceWithArgument(f, functionals.AnyWithArg())
    assert isinstance(found, bool)
    assert isinstance(index, int)


# ----------------------
# Empty-container identities
# ----------------------


@pytest.mark.parametrize("owning_type, variant", real_pairs)
def test_empty_identities_real(owning_type: type[Areal], variant: str) -> None:
    owner = create_container([], owning_type)
    # the owner must be kept alive while the view is used
    c = cast(Areal, as_variant(owner, variant))
    if value_type(owning_type) is int:
        max_value: int | float | bool = 2**63 - 1
        min_value: int | float | bool = -(2**63)
    elif value_type(owning_type) is float:
        max_value = sys.float_info.max
        min_value = -sys.float_info.max
    else:
        max_value = True
        min_value = False
    assert pytnl.algorithms.reduce(c, functionals.Plus()) == 0
    assert pytnl.algorithms.reduce(c, functionals.Multiplies()) == 1
    assert pytnl.algorithms.reduce(c, functionals.Min()) == max_value
    assert pytnl.algorithms.reduce(c, functionals.Max()) == min_value
    assert pytnl.algorithms.reduce(c, functionals.LogicalAnd()) is True
    assert pytnl.algorithms.reduce(c, functionals.LogicalOr()) is False
    assert pytnl.algorithms.reduceWithArgument(c, functionals.MinWithArg()) == (max_value, 0)
    assert pytnl.algorithms.reduceWithArgument(c, functionals.MaxWithArg()) == (min_value, 0)
    assert pytnl.algorithms.reduceWithArgument(c, functionals.AnyWithArg()) == (False, 0)


@pytest.mark.parametrize("owning_type, variant", complex_pairs)
def test_empty_identities_complex(owning_type: type[A], variant: str) -> None:
    owner = create_container([], owning_type)
    c = cast(A, as_variant(owner, variant))
    assert pytnl.algorithms.reduce(c, functionals.Plus()) == 0j
    assert pytnl.algorithms.reduce(c, functionals.Multiplies()) == 1 + 0j


@pytest.mark.parametrize("owning_type, variant", int_pairs)
def test_empty_identities_bitwise(owning_type: type[Aint], variant: str) -> None:
    owner = create_container([], owning_type)
    c = cast(Aint, as_variant(owner, variant))
    assert pytnl.algorithms.reduce(c, functionals.BitAnd()) == -1
    assert pytnl.algorithms.reduce(c, functionals.BitOr()) == 0
    assert pytnl.algorithms.reduce(c, functionals.BitXor()) == 0


# ----------------------
# Single-element containers
# ----------------------


@pytest.mark.parametrize("owning_type, variant", real_pairs)
def test_single_element(owning_type: type[Areal], variant: str) -> None:
    if value_type(owning_type) is bool:
        element: int | float | bool = True
    elif value_type(owning_type) is int:
        element = 7
    else:
        element = 3.5
    owner = create_container([element], owning_type)
    c = cast(Areal, as_variant(owner, variant))
    assert pytnl.algorithms.reduce(c, functionals.Plus()) == element
    assert pytnl.algorithms.reduce(c, functionals.Multiplies()) == element
    assert pytnl.algorithms.reduce(c, functionals.Min()) == element
    assert pytnl.algorithms.reduce(c, functionals.Max()) == element
    assert pytnl.algorithms.reduceWithArgument(c, functionals.MinWithArg()) == (element, 0)
    assert pytnl.algorithms.reduceWithArgument(c, functionals.MaxWithArg()) == (element, 0)
    found, index = pytnl.algorithms.reduceWithArgument(c, functionals.AnyWithArg())
    assert found is (element != 0)
    assert index == 0


@pytest.mark.parametrize("owning_type, variant", complex_pairs)
def test_single_element_complex(owning_type: type[A], variant: str) -> None:
    owner = create_container([2j], owning_type)
    c = cast(A, as_variant(owner, variant))
    assert pytnl.algorithms.reduce(c, functionals.Plus()) == 2j
    assert pytnl.algorithms.reduce(c, functionals.Multiplies()) == 2j


# ----------------------
# Deterministic ties and subranges
# ----------------------


def test_ties() -> None:
    v = create_container([2.0, 1.0, 1.0, 3.0, 3.0], _containers_cuda.Vector_float)
    assert pytnl.algorithms.reduceWithArgument(v, functionals.MinWithArg()) == (1.0, 1)
    assert pytnl.algorithms.reduceWithArgument(v, functionals.MaxWithArg()) == (3.0, 3)
    b = create_container([True, True, False, False], _containers_cuda.Array_bool)
    assert pytnl.algorithms.reduceWithArgument(b, functionals.MinWithArg()) == (False, 2)
    assert pytnl.algorithms.reduceWithArgument(b, functionals.MaxWithArg()) == (True, 0)
    assert pytnl.algorithms.reduceWithArgument(b, functionals.AnyWithArg()) == (True, 0)
    nonzero = create_container([0.0, 0.0, 5.0, 7.0], _containers_cuda.Vector_float)
    assert pytnl.algorithms.reduceWithArgument(nonzero, functionals.AnyWithArg()) == (True, 2)
    zeros = create_container([0.0, 0.0], _containers_cuda.Vector_float)
    assert pytnl.algorithms.reduceWithArgument(zeros, functionals.AnyWithArg()) == (False, 0)


def test_subrange_view() -> None:
    elements = [float(i) for i in range(10)]
    v = create_container(elements, _containers_cuda.Vector_float)
    view = v.getView(2, 7)
    assert pytnl.algorithms.reduce(view, functionals.Plus()) == pytest.approx(sum(elements[2:7]))
    assert pytnl.algorithms.reduce(view, functionals.Min()) == 2.0
    assert pytnl.algorithms.reduceWithArgument(view, functionals.MaxWithArg()) == (6.0, 4)
    assert pytnl.algorithms.reduceWithArgument(view, functionals.AnyWithArg()) == (True, 0)


# ----------------------
# Large containers (exercise the CUDA reduction kernels)
# ----------------------


def test_large_containers() -> None:
    size = 100000
    elements = [float(i) for i in range(size)]
    v = create_container(elements, _containers_cuda.Vector_float)
    assert pytnl.algorithms.reduce(v, functionals.Plus()) == pytest.approx(sum(elements))
    # the plain product overflows, so use mostly ones with a single 2.0 factor
    prod_elements = [1.0] * size
    prod_elements[size // 2] = 2.0
    vp = create_container(prod_elements, _containers_cuda.Vector_float)
    assert pytnl.algorithms.reduce(vp, functionals.Multiplies()) == 2.0
    assert pytnl.algorithms.reduce(v, functionals.Min()) == 0.0
    assert pytnl.algorithms.reduce(v, functionals.Max()) == float(size - 1)
    assert pytnl.algorithms.reduceWithArgument(v, functionals.MinWithArg()) == (0.0, 0)
    assert pytnl.algorithms.reduceWithArgument(v, functionals.MaxWithArg()) == (float(size - 1), size - 1)
    assert pytnl.algorithms.reduceWithArgument(v, functionals.AnyWithArg()) == (True, 1)

    int_elements = [i - 500 for i in range(size)]
    vi = create_container(int_elements, _containers_cuda.Vector_int)
    assert pytnl.algorithms.reduce(vi, functionals.Plus()) == sum(int_elements)
    assert pytnl.algorithms.reduce(vi, functionals.Min()) == -500
    assert pytnl.algorithms.reduce(vi, functionals.BitOr()) == -1
    assert pytnl.algorithms.reduceWithArgument(vi, functionals.MinWithArg()) == (-500, 0)
    assert pytnl.algorithms.reduceWithArgument(vi, functionals.MaxWithArg()) == (size - 501, size - 1)


# ----------------------
# Error handling
# ----------------------


def test_dispatch_errors() -> None:
    v = _containers_cuda.Vector_int(3)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, [1, 2, 3], functionals.Plus())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, v, "plus")
    with pytest.raises(TypeError):
        # the function object must be an instance, not the class
        call_unchecked(pytnl.algorithms.reduce, v, functionals.Plus)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduceWithArgument, [1, 2, 3], functionals.MinWithArg())


def test_unsupported_combinations() -> None:
    vc = _containers_cuda.Vector_complex(2)
    vf = _containers_cuda.Vector_float(2)
    vb = _containers_cuda.Array_bool(2)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, vc, functionals.Min())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, vc, functionals.LogicalAnd())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, vc, functionals.BitAnd())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, vf, functionals.BitAnd())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, vb, functionals.BitAnd())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduceWithArgument, vc, functionals.MinWithArg())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduceWithArgument, vc, functionals.AnyWithArg())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduceWithArgument, vb, functionals.BitAnd())


def test_dispatch_host_containers() -> None:
    # host containers dispatch to the Host algorithms module even when the CUDA modules are loaded
    host = pytnl.containers.Vector[float](3)
    host.setValue(1.5)
    assert pytnl.algorithms.reduce(host, functionals.Plus()) == 4.5
    assert pytnl.algorithms.reduceWithArgument(host, functionals.MaxWithArg()) == (1.5, 0)
    cuda = _containers_cuda.Vector_float(3)
    cuda.setValue(2.5)
    assert pytnl.algorithms.reduce(cuda, functionals.Plus()) == 7.5
