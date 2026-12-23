import sys
from collections.abc import Callable, Collection
from itertools import pairwise
from typing import TypeAliasType, TypeVar, cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

import pytnl._containers
import pytnl.algorithms
from pytnl.algorithms import functionals

# ----------------------
# Configuration
# ----------------------

# Type variables constraining the owning container types (bool arrays have no Vector variant)
A = TypeVar(
    "A",
    pytnl._containers.Array_bool,
    pytnl._containers.Array_int,
    pytnl._containers.Array_float,
    pytnl._containers.Array_complex,
    pytnl._containers.Vector_int,
    pytnl._containers.Vector_float,
    pytnl._containers.Vector_complex,
)
Areal = TypeVar(
    "Areal",
    pytnl._containers.Array_bool,
    pytnl._containers.Array_int,
    pytnl._containers.Array_float,
    pytnl._containers.Vector_int,
    pytnl._containers.Vector_float,
)
Aint = TypeVar(
    "Aint",
    pytnl._containers.Array_int,
    pytnl._containers.Vector_int,
)

# Owning container types to test, grouped by value type
owning_bool_types: list[type[object]] = [pytnl._containers.Array_bool]
owning_int_types: list[type[object]] = [pytnl._containers.Array_int, pytnl._containers.Vector_int]
owning_float_types: list[type[object]] = [pytnl._containers.Array_float, pytnl._containers.Vector_float]
owning_complex_types: list[type[object]] = [pytnl._containers.Array_complex, pytnl._containers.Vector_complex]

# Variants of a container to test: the owning object, its mutable view and its const view
variants = ["self", "view", "const_view"]


def pairs(owning_types: list[type[object]]) -> list[tuple[type[object], str]]:
    return [(t, v) for t in owning_types for v in variants]


scalar_pairs = pairs(owning_bool_types + owning_int_types + owning_float_types + owning_complex_types)
real_pairs = pairs(owning_bool_types + owning_int_types + owning_float_types)
int_pairs = pairs(owning_int_types)
complex_pairs = pairs(owning_complex_types)

# Input and output variants to test for out-of-place scans: the input may be the owning object,
# its mutable view or its const view, the output must be mutable (const outputs are rejected)
scan_variants = [
    ("self", "self"),
    ("self", "view"),
    ("view", "self"),
    ("view", "view"),
    ("const_view", "self"),
    ("const_view", "view"),
]


def scan_triples(owning_types: list[type[object]]) -> list[tuple[type[object], str, str]]:
    return [(t, iv, ov) for t in owning_types for iv, ov in scan_variants]


scan_scalar_triples = scan_triples(owning_bool_types + owning_int_types + owning_float_types + owning_complex_types)
scan_real_triples = scan_triples(owning_bool_types + owning_int_types + owning_float_types)
scan_int_triples = scan_triples(owning_int_types)

# Variants to test for in-place scans: the array must be mutable
mutable_variants = ["self", "view"]

mutable_scalar_pairs = [(t, v) for t in owning_bool_types + owning_int_types + owning_float_types + owning_complex_types for v in mutable_variants]
mutable_real_pairs = [(t, v) for t in owning_bool_types + owning_int_types + owning_float_types for v in mutable_variants]
mutable_int_pairs = [(t, v) for t in owning_int_types for v in mutable_variants]
mutable_complex_pairs = [(t, v) for t in owning_complex_types for v in mutable_variants]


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


# Union of all element types handled by the scan reference implementation
Element = int | float | complex | bool


def cpp_minimum(a: Element, b: Element) -> Element:
    # Min and Max are only used with bool, int and float arrays
    if isinstance(a, complex) or isinstance(b, complex):
        raise AssertionError("Min is not supported for complex values")
    return min(a, b)


def cpp_maximum(a: Element, b: Element) -> Element:
    if isinstance(a, complex) or isinstance(b, complex):
        raise AssertionError("Max is not supported for complex values")
    return max(a, b)


def cpp_binary_op(vt: type[Element], op: object) -> Callable[[Element, Element], Element]:
    """Return a binary function mirroring the C++ semantics of op on the given value type.

    The running value of a C++ scan has the array's value type, so the result of each
    reduction step is converted back to it: Plus on bool arrays narrows the int sum back to
    bool (logical OR), LogicalAnd on int or float arrays stores the bool result as 0/1.
    """
    if isinstance(op, (functionals.BitAnd, functionals.BitOr, functionals.BitXor)):
        return cpp_bitwise_op(op)
    # the conversion back to the array's value type narrows the result of each C++ reduction
    # step (e.g. the int sum of two bools becomes bool); cpp_minimum and cpp_maximum return
    # one of their operands, which already has the array's value type
    narrow = cast("Callable[[object], Element]", vt)
    if isinstance(op, functionals.Plus):
        return lambda a, b: narrow(a + b)
    if isinstance(op, functionals.Multiplies):
        return lambda a, b: narrow(a * b)
    if isinstance(op, functionals.Min):
        return cpp_minimum
    if isinstance(op, functionals.Max):
        return cpp_maximum
    if isinstance(op, functionals.LogicalAnd):
        return lambda a, b: narrow(a != 0 and b != 0)
    assert isinstance(op, functionals.LogicalOr)
    return lambda a, b: narrow(a != 0 or b != 0)


def cpp_bitwise_op(op: object) -> Callable[[Element, Element], Element]:
    """Return a bitwise binary function for BitAnd, BitOr or BitXor (int arrays only)."""

    def bit_and(a: Element, b: Element) -> Element:
        if type(a) is not int or type(b) is not int:
            raise AssertionError("BitAnd requires int values")
        return a & b

    def bit_or(a: Element, b: Element) -> Element:
        if type(a) is not int or type(b) is not int:
            raise AssertionError("BitOr requires int values")
        return a | b

    def bit_xor(a: Element, b: Element) -> Element:
        if type(a) is not int or type(b) is not int:
            raise AssertionError("BitXor requires int values")
        return a ^ b

    if isinstance(op, functionals.BitAnd):
        return bit_and
    if isinstance(op, functionals.BitOr):
        return bit_or
    assert isinstance(op, functionals.BitXor)
    return bit_xor


def numeric_limits_max(vt: type[Element]) -> Element:
    """Return std::numeric_limits<T>::max() for the container value types."""
    if vt is bool:
        return True
    if vt is int:
        return 2**63 - 1
    return sys.float_info.max


def numeric_limits_lowest(vt: type[Element]) -> Element:
    """Return std::numeric_limits<T>::lowest() for the container value types."""
    if vt is bool:
        return False
    if vt is int:
        return -(2**63)
    return -sys.float_info.max


def op_identity(vt: type[Element], op: object) -> Element:
    """Return the identity element which the bindings use for op on the given value type.

    LogicalAnd on non-bool value types uses 1 instead of TNL's numeric_limits<T>::max(),
    which is not idempotent under the operation (see get_scan_identity in the bindings) -
    this keeps the exclusive scan's first element the same on Host and CUDA.
    """
    if isinstance(op, functionals.Plus):
        return vt(0)
    if isinstance(op, functionals.Multiplies):
        return vt(1)
    if isinstance(op, functionals.Min):
        return numeric_limits_max(vt)
    if isinstance(op, functionals.LogicalAnd):
        return vt(1)
    if isinstance(op, functionals.Max):
        return numeric_limits_lowest(vt)
    if isinstance(op, functionals.LogicalOr):
        return vt(0)
    if isinstance(op, functionals.BitAnd):
        return ~0
    return 0


def scan_reference(vt: type[Element], op: object, elements: list[Element]) -> tuple[list[Element], list[Element]]:
    """Compute the expected inclusive and exclusive scan of the elements.

    An exclusive scan writes the identity element as the first output element.
    """
    binop = cpp_binary_op(vt, op)
    identity = op_identity(vt, op)
    inclusive: list[Element] = []
    exclusive: list[Element] = []
    aux: Element = identity
    for x in elements:
        exclusive.append(aux)
        aux = binop(aux, x)
        inclusive.append(aux)
    return inclusive, exclusive


def to_elements(container: A, size: int) -> list[Element]:
    """Read the first size elements of the container into a list (works on Host and CUDA)."""
    return [container[i] for i in range(size)]


def zero_element(container_type: type[object]) -> Element:
    """Return the zero value of the container's value type, for initializing scan outputs."""
    vt = value_type(container_type)
    if vt is bool:
        return False
    if vt is int:
        return 0
    if vt is float:
        return 0.0
    return 0j


def needs_approx(container_type: type[object]) -> bool:
    """Float and complex scan results are compared approximately (parallel reordering of sums)."""
    vt = value_type(container_type)
    return vt is float or vt is complex


def assert_elements_match(actual: list[Element], expected: list[Element], approx: bool) -> None:
    if approx:
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
    else:
        assert actual == expected


# ----------------------
# Hypothesis Strategies
# ----------------------


@st.composite
def complex_numbers(draw: st.DrawFn) -> complex:
    # avoid too small/large exponents
    real: float | None = None
    while real is None or 0 < abs(real) < 1e-30:
        real = draw(st.floats(allow_nan=False, allow_infinity=False, min_value=-1e30, max_value=1e30))
    imag: float | None = None
    while imag is None or 0 < abs(imag) < 1e-30:
        imag = draw(st.floats(allow_nan=False, allow_infinity=False, min_value=-1e30, max_value=1e30))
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
        # NaN is excluded because comparisons with NaN are always false, so the sorting and
        # sortedness tests would violate the strict weak ordering precondition; infinities
        # are excluded to keep the scan sums and products finite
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
    b = create_container([True, False, True], pytnl._containers.Array_bool)
    i = create_container([1, 2, 3], pytnl._containers.Vector_int)
    f = create_container([1.5, 2.5], pytnl._containers.Vector_float)
    c = create_container([1j, 2j], pytnl._containers.Vector_complex)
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
    v = create_container([2.0, 1.0, 1.0, 3.0, 3.0], pytnl._containers.Vector_float)
    assert pytnl.algorithms.reduceWithArgument(v, functionals.MinWithArg()) == (1.0, 1)
    assert pytnl.algorithms.reduceWithArgument(v, functionals.MaxWithArg()) == (3.0, 3)
    b = create_container([True, True, False, False], pytnl._containers.Array_bool)
    assert pytnl.algorithms.reduceWithArgument(b, functionals.MinWithArg()) == (False, 2)
    assert pytnl.algorithms.reduceWithArgument(b, functionals.MaxWithArg()) == (True, 0)
    assert pytnl.algorithms.reduceWithArgument(b, functionals.AnyWithArg()) == (True, 0)
    nonzero = create_container([0.0, 0.0, 5.0, 7.0], pytnl._containers.Vector_float)
    assert pytnl.algorithms.reduceWithArgument(nonzero, functionals.AnyWithArg()) == (True, 2)
    zeros = create_container([0.0, 0.0], pytnl._containers.Vector_float)
    assert pytnl.algorithms.reduceWithArgument(zeros, functionals.AnyWithArg()) == (False, 0)


def test_subrange_view() -> None:
    elements = [float(i) for i in range(10)]
    v = create_container(elements, pytnl._containers.Vector_float)
    view = v.getView(2, 7)
    assert pytnl.algorithms.reduce(view, functionals.Plus()) == pytest.approx(sum(elements[2:7]))
    assert pytnl.algorithms.reduce(view, functionals.Min()) == 2.0
    assert pytnl.algorithms.reduceWithArgument(view, functionals.MaxWithArg()) == (6.0, 4)
    assert pytnl.algorithms.reduceWithArgument(view, functionals.AnyWithArg()) == (True, 0)


# ----------------------
# Large containers (exercise the parallel reduction paths)
# ----------------------


def test_large_containers() -> None:
    size = 1000
    elements = [float(i) for i in range(size)]
    v = create_container(elements, pytnl._containers.Vector_float)
    assert pytnl.algorithms.reduce(v, functionals.Plus()) == pytest.approx(sum(elements))
    # the plain product overflows, so use mostly ones with a single 2.0 factor
    prod_elements = [1.0] * size
    prod_elements[size // 2] = 2.0
    vp = create_container(prod_elements, pytnl._containers.Vector_float)
    assert pytnl.algorithms.reduce(vp, functionals.Multiplies()) == 2.0
    assert pytnl.algorithms.reduce(v, functionals.Min()) == 0.0
    assert pytnl.algorithms.reduce(v, functionals.Max()) == float(size - 1)
    assert pytnl.algorithms.reduceWithArgument(v, functionals.MinWithArg()) == (0.0, 0)
    assert pytnl.algorithms.reduceWithArgument(v, functionals.MaxWithArg()) == (float(size - 1), size - 1)
    assert pytnl.algorithms.reduceWithArgument(v, functionals.AnyWithArg()) == (True, 1)

    int_elements = [i - 500 for i in range(size)]
    vi = create_container(int_elements, pytnl._containers.Vector_int)
    assert pytnl.algorithms.reduce(vi, functionals.Plus()) == sum(int_elements)
    assert pytnl.algorithms.reduce(vi, functionals.Min()) == -500
    assert pytnl.algorithms.reduce(vi, functionals.BitOr()) == -1
    assert pytnl.algorithms.reduceWithArgument(vi, functionals.MinWithArg()) == (-500, 0)
    assert pytnl.algorithms.reduceWithArgument(vi, functionals.MaxWithArg()) == (499, 999)


# ----------------------
# Error handling
# ----------------------


def test_dispatch_errors() -> None:
    v = pytnl._containers.Vector_int(3)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, [1, 2, 3], functionals.Plus())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, 1, functionals.Plus())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, v, "plus")
    with pytest.raises(TypeError):
        # the function object must be an instance, not the class
        call_unchecked(pytnl.algorithms.reduce, v, functionals.Plus)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduceWithArgument, [1, 2, 3], functionals.MinWithArg())


def test_unsupported_combinations() -> None:
    vc = pytnl._containers.Vector_complex(2)
    vf = pytnl._containers.Vector_float(2)
    vb = pytnl._containers.Array_bool(2)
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


def test_unsupported_containers() -> None:
    static = pytnl._containers.StaticVector_3_float([1.0, 2.0, 3.0])
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, static, functionals.Plus())
    # NDArray containers are not supported, not even 1D ones
    nd1 = pytnl._containers.NDArray_1_int()
    nd1.setSizes(3)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, nd1, functionals.Plus())
    nd2 = pytnl._containers.NDArray_2_int()
    nd2.setSizes(2, 3)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, nd2, functionals.Plus())
    # DistributedArray containers are not supported either
    da = pytnl._containers.DistributedArray_int()
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.reduce, da, functionals.Plus())


# NOTE: The scan calls in the parametrized tests below go through call_unchecked, because
# pyright cannot resolve the scan overloads for container TypeVars spanning multiple value
# types (the input and output must be narrowed to the same value-type group together).
# The overload signatures are still exercised statically by the tests with concrete
# container types below, and by the bitwise tests, which use the int-only TypeVar Aint.


@pytest.mark.parametrize("owning_type, input_variant, output_variant", scan_scalar_triples)
@given(data=st.data())
def test_scan_plus(owning_type: type[A], input_variant: str, output_variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, input_variant, max_abs=10.0))
    out = create_container([zero_element(owning_type)] * len(elements), owning_type)
    out_arg = cast(A, as_variant(out, output_variant))
    inclusive, exclusive = scan_reference(value_type(owning_type), functionals.Plus(), elements)
    call_unchecked(pytnl.algorithms.inclusiveScan, c, out_arg, functionals.Plus())
    assert_elements_match(to_elements(out, len(elements)), inclusive, needs_approx(owning_type))
    call_unchecked(pytnl.algorithms.exclusiveScan, c, out_arg, functionals.Plus())
    assert_elements_match(to_elements(out, len(elements)), exclusive, needs_approx(owning_type))


@pytest.mark.parametrize("owning_type, input_variant, output_variant", scan_scalar_triples)
@given(data=st.data())
def test_scan_multiplies(owning_type: type[A], input_variant: str, output_variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, input_variant, max_abs=2.0))
    out = create_container([zero_element(owning_type)] * len(elements), owning_type)
    out_arg = cast(A, as_variant(out, output_variant))
    inclusive, exclusive = scan_reference(value_type(owning_type), functionals.Multiplies(), elements)
    call_unchecked(pytnl.algorithms.inclusiveScan, c, out_arg, functionals.Multiplies())
    assert_elements_match(to_elements(out, len(elements)), inclusive, needs_approx(owning_type))
    call_unchecked(pytnl.algorithms.exclusiveScan, c, out_arg, functionals.Multiplies())
    assert_elements_match(to_elements(out, len(elements)), exclusive, needs_approx(owning_type))


# ----------------------
# Scan: out-of-place, Min and Max (real value types)
# ----------------------


@pytest.mark.parametrize("owning_type, input_variant, output_variant", scan_real_triples)
@given(data=st.data())
def test_scan_min_max(owning_type: type[Areal], input_variant: str, output_variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, input_variant))
    out = create_container([zero_element(owning_type)] * len(elements), owning_type)
    out_arg = cast(Areal, as_variant(out, output_variant))
    inclusive, exclusive = scan_reference(value_type(owning_type), functionals.Min(), elements)
    call_unchecked(pytnl.algorithms.inclusiveScan, c, out_arg, functionals.Min())
    assert_elements_match(to_elements(out, len(elements)), inclusive, False)
    call_unchecked(pytnl.algorithms.exclusiveScan, c, out_arg, functionals.Min())
    assert_elements_match(to_elements(out, len(elements)), exclusive, False)
    inclusive, exclusive = scan_reference(value_type(owning_type), functionals.Max(), elements)
    call_unchecked(pytnl.algorithms.inclusiveScan, c, out_arg, functionals.Max())
    assert_elements_match(to_elements(out, len(elements)), inclusive, False)
    call_unchecked(pytnl.algorithms.exclusiveScan, c, out_arg, functionals.Max())
    assert_elements_match(to_elements(out, len(elements)), exclusive, False)


# ----------------------
# Scan: out-of-place, LogicalAnd and LogicalOr (real value types)
# ----------------------


@pytest.mark.parametrize("owning_type, input_variant, output_variant", scan_real_triples)
@given(data=st.data())
def test_scan_logical(owning_type: type[Areal], input_variant: str, output_variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, input_variant))
    out = create_container([zero_element(owning_type)] * len(elements), owning_type)
    out_arg = cast(Areal, as_variant(out, output_variant))
    inclusive, exclusive = scan_reference(value_type(owning_type), functionals.LogicalAnd(), elements)
    call_unchecked(pytnl.algorithms.inclusiveScan, c, out_arg, functionals.LogicalAnd())
    assert_elements_match(to_elements(out, len(elements)), inclusive, False)
    call_unchecked(pytnl.algorithms.exclusiveScan, c, out_arg, functionals.LogicalAnd())
    assert_elements_match(to_elements(out, len(elements)), exclusive, False)
    inclusive, exclusive = scan_reference(value_type(owning_type), functionals.LogicalOr(), elements)
    call_unchecked(pytnl.algorithms.inclusiveScan, c, out_arg, functionals.LogicalOr())
    assert_elements_match(to_elements(out, len(elements)), inclusive, False)
    call_unchecked(pytnl.algorithms.exclusiveScan, c, out_arg, functionals.LogicalOr())
    assert_elements_match(to_elements(out, len(elements)), exclusive, False)


# ----------------------
# Scan: out-of-place, bitwise operations (int value type only)
# ----------------------


@pytest.mark.parametrize("owning_type, input_variant, output_variant", scan_int_triples)
@given(data=st.data())
def test_scan_bitwise(owning_type: type[Aint], input_variant: str, output_variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, input_variant, max_abs=2**31))
    out = create_container([zero_element(owning_type)] * len(elements), owning_type)
    out_arg = cast(Aint, as_variant(out, output_variant))
    for op in (functionals.BitAnd(), functionals.BitOr(), functionals.BitXor()):
        inclusive, exclusive = scan_reference(value_type(owning_type), op, elements)
        pytnl.algorithms.inclusiveScan(c, out_arg, op)
        assert_elements_match(to_elements(out, len(elements)), inclusive, False)
        pytnl.algorithms.exclusiveScan(c, out_arg, op)
        assert_elements_match(to_elements(out, len(elements)), exclusive, False)


# ----------------------
# Scan: in-place
# ----------------------


def restore_elements(c: A, elements: list[Element]) -> None:
    """Restore the input data after an in-place scan overwrote it."""
    for i, val in enumerate(elements):
        c[i] = val  # type: ignore[assignment, call-overload]


@pytest.mark.parametrize("owning_type, variant", mutable_scalar_pairs)
@given(data=st.data())
def test_inplace_scan_plus(owning_type: type[A], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant, max_abs=10.0))
    inclusive, exclusive = scan_reference(value_type(owning_type), functionals.Plus(), elements)
    call_unchecked(pytnl.algorithms.inplaceInclusiveScan, c, functionals.Plus())
    assert_elements_match(to_elements(c, len(elements)), inclusive, needs_approx(owning_type))
    restore_elements(c, elements)
    call_unchecked(pytnl.algorithms.inplaceExclusiveScan, c, functionals.Plus())
    assert_elements_match(to_elements(c, len(elements)), exclusive, needs_approx(owning_type))


@pytest.mark.parametrize("owning_type, variant", mutable_scalar_pairs)
@given(data=st.data())
def test_inplace_scan_multiplies(owning_type: type[A], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant, max_abs=2.0))
    inclusive, exclusive = scan_reference(value_type(owning_type), functionals.Multiplies(), elements)
    call_unchecked(pytnl.algorithms.inplaceInclusiveScan, c, functionals.Multiplies())
    assert_elements_match(to_elements(c, len(elements)), inclusive, needs_approx(owning_type))
    restore_elements(c, elements)
    call_unchecked(pytnl.algorithms.inplaceExclusiveScan, c, functionals.Multiplies())
    assert_elements_match(to_elements(c, len(elements)), exclusive, needs_approx(owning_type))


@pytest.mark.parametrize("owning_type, variant", mutable_real_pairs)
@given(data=st.data())
def test_inplace_scan_min_max(owning_type: type[Areal], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant))
    for op in (functionals.Min(), functionals.Max()):
        inclusive, exclusive = scan_reference(value_type(owning_type), op, elements)
        call_unchecked(pytnl.algorithms.inplaceInclusiveScan, c, op)
        assert_elements_match(to_elements(c, len(elements)), inclusive, False)
        restore_elements(c, elements)
        call_unchecked(pytnl.algorithms.inplaceExclusiveScan, c, op)
        assert_elements_match(to_elements(c, len(elements)), exclusive, False)
        restore_elements(c, elements)


@pytest.mark.parametrize("owning_type, variant", mutable_real_pairs)
@given(data=st.data())
def test_inplace_scan_logical(owning_type: type[Areal], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant))
    for op in (functionals.LogicalAnd(), functionals.LogicalOr()):
        inclusive, exclusive = scan_reference(value_type(owning_type), op, elements)
        call_unchecked(pytnl.algorithms.inplaceInclusiveScan, c, op)
        assert_elements_match(to_elements(c, len(elements)), inclusive, False)
        restore_elements(c, elements)
        call_unchecked(pytnl.algorithms.inplaceExclusiveScan, c, op)
        assert_elements_match(to_elements(c, len(elements)), exclusive, False)
        restore_elements(c, elements)


@pytest.mark.parametrize("owning_type, variant", mutable_int_pairs)
@given(data=st.data())
def test_inplace_scan_bitwise(owning_type: type[Aint], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant, max_abs=2**31))
    for op in (functionals.BitAnd(), functionals.BitOr(), functionals.BitXor()):
        inclusive, exclusive = scan_reference(value_type(owning_type), op, elements)
        pytnl.algorithms.inplaceInclusiveScan(c, op)
        assert_elements_match(to_elements(c, len(elements)), inclusive, False)
        restore_elements(c, elements)
        pytnl.algorithms.inplaceExclusiveScan(c, op)
        assert_elements_match(to_elements(c, len(elements)), exclusive, False)
        restore_elements(c, elements)


# ----------------------
# Scan: bool and logical semantics on other value types
# ----------------------


def test_scan_bool_semantics() -> None:
    # on bool arrays, Plus acts as a logical OR and Multiplies as a logical AND (the C++
    # result of each step is narrowed back to bool)
    b = create_container([True, False, True, True], pytnl._containers.Array_bool)
    out = pytnl._containers.Array_bool(4)
    pytnl.algorithms.inclusiveScan(b, out, functionals.Plus())
    assert to_elements(out, 4) == [True, True, True, True]
    pytnl.algorithms.inclusiveScan(b, out, functionals.Multiplies())
    assert to_elements(out, 4) == [True, False, False, False]
    pytnl.algorithms.inclusiveScan(b, out, functionals.Min())
    assert to_elements(out, 4) == [True, False, False, False]
    pytnl.algorithms.inclusiveScan(b, out, functionals.Max())
    assert to_elements(out, 4) == [True, True, True, True]
    pytnl.algorithms.inclusiveScan(b, out, functionals.LogicalAnd())
    assert to_elements(out, 4) == [True, False, False, False]
    pytnl.algorithms.inclusiveScan(b, out, functionals.LogicalOr())
    assert to_elements(out, 4) == [True, True, True, True]
    # exclusive scans start from the identity element
    pytnl.algorithms.exclusiveScan(b, out, functionals.LogicalAnd())
    assert to_elements(out, 4) == [True, True, False, False]
    pytnl.algorithms.exclusiveScan(b, out, functionals.Min())
    assert to_elements(out, 4) == [True, True, False, False]


def test_scan_int_logical_semantics() -> None:
    # on int and float arrays, LogicalAnd and LogicalOr store the bool result as 0/1
    v = create_container([0, 5, 0, 7], pytnl._containers.Vector_int)
    out = pytnl._containers.Vector_int(4)
    pytnl.algorithms.inclusiveScan(v, out, functionals.LogicalAnd())
    assert to_elements(out, 4) == [0, 0, 0, 0]
    pytnl.algorithms.inclusiveScan(v, out, functionals.LogicalOr())
    assert to_elements(out, 4) == [0, 1, 1, 1]
    v2 = create_container([3, 5, 0, 7], pytnl._containers.Vector_int)
    pytnl.algorithms.inclusiveScan(v2, out, functionals.LogicalAnd())
    assert to_elements(out, 4) == [1, 1, 0, 0]
    f = create_container([1.5, 0.0, 2.5], pytnl._containers.Vector_float)
    f_out = pytnl._containers.Vector_float(3)
    pytnl.algorithms.inclusiveScan(f, f_out, functionals.LogicalOr())
    assert to_elements(f_out, 3) == [1.0, 1.0, 1.0]
    pytnl.algorithms.exclusiveScan(f, f_out, functionals.LogicalOr())
    assert to_elements(f_out, 3) == [0.0, 1.0, 1.0]


def test_scan_exclusive_identity_first_element() -> None:
    vi = create_container([5, 3], pytnl._containers.Vector_int)
    vo = pytnl._containers.Vector_int(2)
    pytnl.algorithms.exclusiveScan(vi, vo, functionals.Min())
    assert to_elements(vo, 2)[0] == 2**63 - 1
    pytnl.algorithms.exclusiveScan(vi, vo, functionals.Max())
    assert to_elements(vo, 2)[0] == -(2**63)
    pytnl.algorithms.exclusiveScan(vi, vo, functionals.BitAnd())
    assert to_elements(vo, 2)[0] == -1
    pytnl.algorithms.exclusiveScan(vi, vo, functionals.BitOr())
    assert to_elements(vo, 2)[0] == 0
    vf = create_container([1.5, 2.5], pytnl._containers.Vector_float)
    vfo = pytnl._containers.Vector_float(2)
    pytnl.algorithms.exclusiveScan(vf, vfo, functionals.Min())
    assert to_elements(vfo, 2)[0] == sys.float_info.max
    pytnl.algorithms.exclusiveScan(vf, vfo, functionals.Max())
    assert to_elements(vfo, 2)[0] == -sys.float_info.max
    vb = create_container([True, False], pytnl._containers.Array_bool)
    vbo = pytnl._containers.Array_bool(2)
    pytnl.algorithms.exclusiveScan(vb, vbo, functionals.LogicalAnd())
    assert to_elements(vbo, 2)[0] is True
    vc = create_container([2j, 1j], pytnl._containers.Vector_complex)
    vco = pytnl._containers.Vector_complex(2)
    pytnl.algorithms.exclusiveScan(vc, vco, functionals.Multiplies())
    assert to_elements(vco, 2)[0] == 1 + 0j
    pytnl.algorithms.exclusiveScan(vc, vco, functionals.Plus())
    assert to_elements(vco, 2)[0] == 0j


def test_scan_concrete_container_calls() -> None:
    # the scan functions are callable with concrete container types (checked statically) and
    # return None (annotated and verified by the type checkers)
    v = create_container([1.0, 2.0], pytnl._containers.Vector_float)
    out = pytnl._containers.Vector_float(2)
    pytnl.algorithms.inclusiveScan(v, out, functionals.Plus())
    assert to_elements(out, 2) == [1.0, 3.0]
    pytnl.algorithms.exclusiveScan(v, out, functionals.Plus())
    assert to_elements(out, 2) == [0.0, 1.0]
    pytnl.algorithms.inplaceInclusiveScan(v, functionals.Plus())
    assert to_elements(v, 2) == [1.0, 3.0]
    pytnl.algorithms.inplaceExclusiveScan(v, functionals.Plus())
    assert to_elements(v, 2) == [0.0, 1.0]


# ----------------------
# Scan: subranges, output offsets and empty ranges
# ----------------------


def test_scan_subrange_and_output_offset() -> None:
    elements = [float(i) for i in range(10)]
    v = create_container(elements, pytnl._containers.Vector_float)
    out = create_container([-1.0] * 12, pytnl._containers.Vector_float)
    pytnl.algorithms.inclusiveScan(v, out, functionals.Plus(), begin=2, end=7, outputBegin=3)
    # sums of integer-valued floats are exact regardless of the evaluation order
    assert to_elements(out, 12) == [-1.0] * 3 + [2.0, 5.0, 9.0, 14.0, 20.0] + [-1.0] * 4
    pytnl.algorithms.exclusiveScan(v, out, functionals.Plus(), begin=2, end=7, outputBegin=3)
    assert to_elements(out, 12) == [-1.0] * 3 + [0.0, 2.0, 5.0, 9.0, 14.0] + [-1.0] * 4
    # end == 0 means the input size
    pytnl.algorithms.inclusiveScan(v, out, functionals.Plus(), begin=8, end=0, outputBegin=10)
    assert to_elements(out, 12) == [-1.0] * 3 + [0.0, 2.0, 5.0, 9.0, 14.0] + [-1.0] * 2 + [8.0, 17.0]
    # in-place subrange
    pytnl.algorithms.inplaceInclusiveScan(v, functionals.Plus(), begin=2, end=5)
    assert to_elements(v, 10) == [0.0, 1.0, 2.0, 5.0, 9.0] + [float(i) for i in range(5, 10)]
    pytnl.algorithms.inplaceExclusiveScan(v, functionals.Plus(), begin=6, end=9)
    assert to_elements(v, 10) == [0.0, 1.0, 2.0, 5.0, 9.0, 5.0, 0.0, 6.0, 13.0, 9.0]


def test_scan_input_subrange_view() -> None:
    elements = [float(i) for i in range(10)]
    v = create_container(elements, pytnl._containers.Vector_float)
    out = create_container([-1.0] * 5, pytnl._containers.Vector_float)
    # begin and end are relative to the view
    pytnl.algorithms.inclusiveScan(v.getView(2, 7), out, functionals.Plus(), begin=1, end=4)
    assert to_elements(out, 5) == [3.0, 7.0, 12.0, -1.0, -1.0]
    pytnl.algorithms.exclusiveScan(v.getConstView(2, 7), out, functionals.Plus(), begin=1, end=4, outputBegin=2)
    assert to_elements(out, 5) == [3.0, 7.0, 0.0, 3.0, 7.0]


@pytest.mark.parametrize("owning_type", owning_bool_types + owning_int_types + owning_float_types + owning_complex_types)
def test_scan_empty_and_degenerate_ranges(owning_type: type[A]) -> None:
    # empty input (size 0): nothing is written
    empty = create_container([], owning_type)
    out = create_container([zero_element(owning_type)] * 3, owning_type)
    initial = to_elements(out, 3)
    call_unchecked(pytnl.algorithms.inclusiveScan, empty, out, functionals.Plus())
    call_unchecked(pytnl.algorithms.exclusiveScan, empty, out, functionals.Plus())
    assert to_elements(out, 3) == initial
    # in-place scans of empty arrays and degenerate ranges do nothing
    call_unchecked(pytnl.algorithms.inplaceInclusiveScan, empty, functionals.Plus())
    call_unchecked(pytnl.algorithms.inplaceExclusiveScan, empty, functionals.Plus())
    if value_type(owning_type) is bool:
        element: Element = True
    elif value_type(owning_type) is int:
        element = 7
    elif value_type(owning_type) is float:
        element = 3.5
    else:
        element = 2j
    v = create_container([element, element, element], owning_type)
    call_unchecked(pytnl.algorithms.inplaceInclusiveScan, v, functionals.Plus(), 1, 1)
    call_unchecked(pytnl.algorithms.inplaceExclusiveScan, v, functionals.Plus(), 2, 2)
    assert to_elements(v, 3) == [element, element, element]
    out2 = create_container([zero_element(owning_type)] * 3, owning_type)
    initial2 = to_elements(out2, 3)
    call_unchecked(pytnl.algorithms.inclusiveScan, v, out2, functionals.Plus(), 3, 0)
    call_unchecked(pytnl.algorithms.exclusiveScan, v, out2, functionals.Plus(), 3, 3)
    assert to_elements(out2, 3) == initial2


def test_scan_exact_alias() -> None:
    # passing the same view as the input and the output works in-place, like the inplace
    # functions (partially overlapping views are rejected, see the error tests)
    elements = [1.0, 2.0, 3.0, 4.0]
    v1 = create_container(elements, pytnl._containers.Vector_float)
    pytnl.algorithms.inclusiveScan(v1, v1, functionals.Plus())
    assert to_elements(v1, 4) == [1.0, 3.0, 6.0, 10.0]
    v2 = create_container(elements, pytnl._containers.Vector_float)
    pytnl.algorithms.exclusiveScan(v2.getView(), v2.getView(), functionals.Plus())
    assert to_elements(v2, 4) == [0.0, 1.0, 3.0, 6.0]
    v3 = create_container(elements, pytnl._containers.Vector_float)
    pytnl.algorithms.inplaceExclusiveScan(v3, functionals.Plus())
    assert to_elements(v2, 4) == to_elements(v3, 4)


def test_scan_exact_alias_multiblock() -> None:
    # whole-array exact aliasing on data large enough to exercise the multi-block
    # parallel scan paths (the host scan splits into multiple OpenMP blocks above 1024
    # elements)
    size = 4096
    v = create_container([1.0] * size, pytnl._containers.Vector_float)
    pytnl.algorithms.inclusiveScan(v, v, functionals.Plus())
    assert to_elements(v, size) == [float(i + 1) for i in range(size)]
    v2 = create_container([1.0] * size, pytnl._containers.Vector_float)
    pytnl.algorithms.exclusiveScan(v2, v2, functionals.Plus())
    assert to_elements(v2, size) == [float(i) for i in range(size)]
    v3 = create_container([1.0] * size, pytnl._containers.Vector_float)
    pytnl.algorithms.inplaceExclusiveScan(v3, functionals.Plus())
    assert to_elements(v3, size) == to_elements(v2, size)
    # the same for an int array with a bitwise operation
    vi = create_container(list(range(size)), pytnl._containers.Vector_int)
    pytnl.algorithms.inclusiveScan(vi, vi, functionals.BitXor())
    expected: list[Element] = []
    acc = 0
    for x in range(size):
        acc ^= x
        expected.append(acc)
    assert to_elements(vi, size) == expected


def test_scan_alias_offset_views() -> None:
    # the same absolute range is expressed through two different views with nonzero offsets:
    # the input view starts at index 100 with begin=50, the output view starts at index 150,
    # so both cover [150, 4200) of the underlying array and the scan works in-place
    elements: list[Element] = [float(i % 5 + 1) for i in range(4200)]
    v = create_container(elements, pytnl._containers.Vector_float)
    pytnl.algorithms.inclusiveScan(v.getView(100, 4200), v.getView(150, 4200), functionals.Plus(), begin=50)
    # the head of the array before the scanned range is left untouched
    assert to_elements(v, 150) == elements[:150]
    inclusive, _exclusive = scan_reference(float, functionals.Plus(), elements[150:])
    assert to_elements(v, 4200)[150:] == pytest.approx(inclusive)
    # exclusive scan with the roles of the offsets swapped
    v2 = create_container(elements, pytnl._containers.Vector_float)
    pytnl.algorithms.exclusiveScan(v2.getView(150, 4200), v2.getView(100, 4200), functionals.Plus(), end=4050, outputBegin=50)
    assert to_elements(v2, 100) == elements[:100]
    _inclusive, exclusive = scan_reference(float, functionals.Plus(), elements[150:])
    assert to_elements(v2, 4200)[150:] == pytest.approx(exclusive)


# ----------------------
# Scan: large containers (exercise the parallel scan paths)
# ----------------------


def test_large_containers_scan() -> None:
    # larger than the minimal OpenMP block size (1024), so the host scan is split into
    # multiple blocks and combined by the parallel two-phase algorithm
    size = 4096
    elements = [float(i) for i in range(size)]
    v = create_container(elements, pytnl._containers.Vector_float)
    out = pytnl._containers.Vector_float(size)
    pytnl.algorithms.inclusiveScan(v, out, functionals.Plus())
    assert to_elements(out, size) == pytest.approx([float(i * (i + 1) // 2) for i in range(size)])
    pytnl.algorithms.exclusiveScan(v, out, functionals.Plus())
    assert to_elements(out, size) == pytest.approx([float(i * (i - 1) // 2) for i in range(size)])
    # min and max scans are exact even in parallel (no rounding)
    pytnl.algorithms.inclusiveScan(v, out, functionals.Min())
    assert to_elements(out, size) == [0.0] * size
    pytnl.algorithms.inclusiveScan(v, out, functionals.Max())
    assert to_elements(out, size) == [float(i) for i in range(size)]

    int_elements = [i - 500 for i in range(size)]
    vi = create_container(int_elements, pytnl._containers.Vector_int)
    vo = pytnl._containers.Vector_int(size)
    pytnl.algorithms.inclusiveScan(vi, vo, functionals.BitOr())
    expected: list[Element] = []
    acc = 0
    for x in int_elements:
        acc |= x
        expected.append(acc)
    assert to_elements(vo, size) == expected
    pytnl.algorithms.exclusiveScan(vi, vo, functionals.BitXor())
    expected = []
    acc = 0
    for x in int_elements:
        expected.append(acc)
        acc ^= x
    assert to_elements(vo, size) == expected

    # sums of integer-valued complex components are exact regardless of the evaluation order
    complex_elements = [complex(i, -i) for i in range(size)]
    vc = create_container(complex_elements, pytnl._containers.Vector_complex)
    vco = pytnl._containers.Vector_complex(size)
    pytnl.algorithms.inclusiveScan(vc, vco, functionals.Plus())
    assert to_elements(vco, size) == [complex(i * (i + 1) // 2, -i * (i + 1) // 2) for i in range(size)]


def test_scan_logical_and_large() -> None:
    # LogicalAnd on non-bool arrays with data large enough to exercise the multi-block
    # parallel paths: the normalized identity (1, not numeric_limits<T>::max()) must produce
    # the same results on all code paths, including the exclusive scan's first element
    size = 4096
    elements: list[Element] = [1.0 if i % 4 != 2 else 0.0 for i in range(size)]
    v = create_container(elements, pytnl._containers.Vector_float)
    out = pytnl._containers.Vector_float(size)
    inclusive, exclusive = scan_reference(float, functionals.LogicalAnd(), elements)
    pytnl.algorithms.inclusiveScan(v, out, functionals.LogicalAnd())
    assert to_elements(out, size) == inclusive
    pytnl.algorithms.exclusiveScan(v, out, functionals.LogicalAnd())
    assert to_elements(out, size) == exclusive
    assert exclusive[0] == 1.0

    int_elements: list[Element] = [1 if i % 4 != 2 else 0 for i in range(size)]
    vi = create_container(int_elements, pytnl._containers.Vector_int)
    incl_int, excl_int = scan_reference(int, functionals.LogicalAnd(), int_elements)
    pytnl.algorithms.inclusiveScan(vi, vi, functionals.LogicalAnd())
    assert to_elements(vi, size) == incl_int
    restore_elements(vi, int_elements)
    pytnl.algorithms.inplaceExclusiveScan(vi, functionals.LogicalAnd())
    assert to_elements(vi, size) == excl_int
    assert excl_int[0] == 1


# ----------------------
# Scan: error handling
# ----------------------


def test_scan_range_errors() -> None:
    v = create_container([1.0, 2.0, 3.0], pytnl._containers.Vector_float)
    out = pytnl._containers.Vector_float(3)
    with pytest.raises(IndexError):
        pytnl.algorithms.inclusiveScan(v, out, functionals.Plus(), begin=-1)
    with pytest.raises(IndexError):
        pytnl.algorithms.inclusiveScan(v, out, functionals.Plus(), begin=4)
    with pytest.raises(IndexError):
        pytnl.algorithms.exclusiveScan(v, out, functionals.Plus(), end=4)
    with pytest.raises(IndexError):
        pytnl.algorithms.exclusiveScan(v, out, functionals.Plus(), begin=2, end=1)
    with pytest.raises(IndexError):
        pytnl.algorithms.inclusiveScan(v, out, functionals.Plus(), outputBegin=-1)
    with pytest.raises(IndexError):
        pytnl.algorithms.inclusiveScan(v, out, functionals.Plus(), outputBegin=1)
    small = pytnl._containers.Vector_float(2)
    with pytest.raises(IndexError):
        pytnl.algorithms.inclusiveScan(v, small, functionals.Plus())
    with pytest.raises(IndexError):
        pytnl.algorithms.exclusiveScan(v.getView(1), small, functionals.Plus(), outputBegin=1)
    with pytest.raises(IndexError):
        pytnl.algorithms.inplaceInclusiveScan(v, functionals.Plus(), begin=-1)
    with pytest.raises(IndexError):
        pytnl.algorithms.inplaceExclusiveScan(v, functionals.Plus(), end=4)


def test_scan_overlapping_views() -> None:
    v = create_container([1.0] * 10, pytnl._containers.Vector_float)
    with pytest.raises(ValueError, match="overlap"):
        pytnl.algorithms.inclusiveScan(v.getView(0, 8), v.getView(2, 10), functionals.Plus())
    with pytest.raises(ValueError, match="overlap"):
        pytnl.algorithms.exclusiveScan(v.getView(2, 10), v, functionals.Plus())
    # identical ranges are allowed (in-place semantics)
    pytnl.algorithms.inclusiveScan(v, v.getView(), functionals.Plus())
    assert to_elements(v, 10) == [float(i + 1) for i in range(10)]


def test_scan_const_output_rejected() -> None:
    v = create_container([1.0, 2.0], pytnl._containers.Vector_float)
    const_out = v.getConstView()
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inclusiveScan, v, const_out, functionals.Plus())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.exclusiveScan, v, const_out, functionals.Plus())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inplaceInclusiveScan, const_out, functionals.Plus())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inplaceExclusiveScan, const_out, functionals.Plus())


def test_scan_unsupported_combinations() -> None:
    vc = pytnl._containers.Vector_complex(2)
    vco = pytnl._containers.Vector_complex(2)
    vf = pytnl._containers.Vector_float(2)
    vfo = pytnl._containers.Vector_float(2)
    vb = pytnl._containers.Array_bool(2)
    vbo = pytnl._containers.Array_bool(2)
    vi = pytnl._containers.Vector_int(2)
    vio = pytnl._containers.Vector_int(2)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inclusiveScan, vc, vco, functionals.Min())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.exclusiveScan, vc, vco, functionals.LogicalAnd())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inclusiveScan, vc, vco, functionals.BitAnd())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inclusiveScan, vf, vfo, functionals.BitAnd())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inclusiveScan, vb, vbo, functionals.BitAnd())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inplaceInclusiveScan, vf, functionals.BitXor())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inplaceExclusiveScan, vb, functionals.BitOr())
    # reductions with argument are not supported by scans
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inclusiveScan, vi, vio, functionals.MinWithArg())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.exclusiveScan, vi, vio, functionals.MaxWithArg())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inplaceInclusiveScan, vi, functionals.AnyWithArg())


def test_scan_dispatch_errors() -> None:
    v = pytnl._containers.Vector_int(3)
    out = pytnl._containers.Vector_int(3)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inclusiveScan, [1, 2, 3], out, functionals.Plus())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.exclusiveScan, v, [0, 0, 0], functionals.Plus())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inclusiveScan, v, out, "plus")
    with pytest.raises(TypeError):
        # the function object must be an instance, not the class
        call_unchecked(pytnl.algorithms.inclusiveScan, v, out, functionals.Plus)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inplaceInclusiveScan, v, functionals.Multiplies)


def test_scan_unsupported_containers() -> None:
    static = pytnl._containers.StaticVector_3_float([1.0, 2.0, 3.0])
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inclusiveScan, static, static, functionals.Plus())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inplaceExclusiveScan, static, functionals.Plus())
    # NDArray containers are not supported, not even 1D ones
    nd1 = pytnl._containers.NDArray_1_int()
    nd1.setSizes(3)
    out = pytnl._containers.Vector_int(3)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inclusiveScan, nd1, out, functionals.Plus())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inplaceExclusiveScan, nd1, functionals.Plus())
    # DistributedArray containers are not supported either
    da = pytnl._containers.DistributedArray_int()
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inclusiveScan, da, out, functionals.Plus())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.inplaceExclusiveScan, da, functionals.Plus())


# ----------------------
# Sort: in-place sorting (real value types)
# ----------------------


@pytest.mark.parametrize("owning_type, variant", mutable_real_pairs)
@given(data=st.data())
def test_sort_ascending_descending(owning_type: type[Areal], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant))
    pytnl.algorithms.ascendingSort(c)
    assert to_elements(c, len(elements)) == sorted(real_elements(elements))
    assert pytnl.algorithms.isAscending(c) is True
    pytnl.algorithms.descendingSort(c)
    assert to_elements(c, len(elements)) == sorted(real_elements(elements), reverse=True)
    assert pytnl.algorithms.isDescending(c) is True


@pytest.mark.parametrize("owning_type, variant", mutable_real_pairs)
@given(data=st.data())
def test_sort_with_comparators(owning_type: type[Areal], variant: str, data: st.DataObject) -> None:
    c, elements, _owner = data.draw(container_strategy(owning_type, variant))
    pytnl.algorithms.sort(c, functionals.Less())
    assert to_elements(c, len(elements)) == sorted(real_elements(elements))
    assert pytnl.algorithms.isSorted(c, functionals.Less()) is True
    pytnl.algorithms.sort(c, functionals.Greater())
    assert to_elements(c, len(elements)) == sorted(real_elements(elements), reverse=True)
    assert pytnl.algorithms.isSorted(c, functionals.Greater()) is True


@pytest.mark.parametrize("owning_type, variant", real_pairs)
@given(data=st.data())
def test_is_sorted_checks(owning_type: type[Areal], variant: str, data: st.DataObject) -> None:
    c, elements, owner = data.draw(container_strategy(owning_type, variant))
    reals = real_elements(elements)
    expected_ascending = all(a <= b for a, b in pairwise(reals))
    expected_descending = all(a >= b for a, b in pairwise(reals))
    assert pytnl.algorithms.isAscending(c) is expected_ascending
    assert pytnl.algorithms.isDescending(c) is expected_descending
    assert pytnl.algorithms.isSorted(c, functionals.Less()) is expected_ascending
    assert pytnl.algorithms.isSorted(c, functionals.Greater()) is expected_descending
    # the checks also work on sorted data (a view or const view must see the sorted owner);
    # arrays with less than two distinct elements are sorted in both directions
    all_equal = all(a == b for a, b in pairwise(reals))
    pytnl.algorithms.ascendingSort(owner)
    assert pytnl.algorithms.isAscending(c) is True
    assert pytnl.algorithms.isDescending(c) is all_equal
    assert pytnl.algorithms.isSorted(c, functionals.Greater()) is all_equal
    pytnl.algorithms.descendingSort(owner)
    assert pytnl.algorithms.isDescending(c) is True
    assert pytnl.algorithms.isSorted(c, functionals.Less()) is all_equal


def test_sort_empty_single_and_duplicates() -> None:
    # empty arrays are trivially sorted and sorting them does nothing
    v = create_container([], pytnl._containers.Vector_float)
    pytnl.algorithms.ascendingSort(v)
    pytnl.algorithms.descendingSort(v)
    pytnl.algorithms.sort(v, functionals.Less())
    assert pytnl.algorithms.isAscending(v) is True
    assert pytnl.algorithms.isDescending(v) is True
    assert pytnl.algorithms.isSorted(v, functionals.Less()) is True
    # single-element arrays are trivially sorted in both directions
    v1 = create_container([42.0], pytnl._containers.Vector_float)
    pytnl.algorithms.descendingSort(v1)
    assert to_elements(v1, 1) == [42.0]
    assert pytnl.algorithms.isAscending(v1) is True
    assert pytnl.algorithms.isDescending(v1) is True
    # duplicates (equal adjacent elements keep both directions sorted)
    d = create_container([2.0, 1.0, 2.0, 1.0, 1.0], pytnl._containers.Vector_float)
    pytnl.algorithms.ascendingSort(d)
    assert to_elements(d, 5) == [1.0, 1.0, 1.0, 2.0, 2.0]
    assert pytnl.algorithms.isAscending(d) is True
    assert pytnl.algorithms.isDescending(d) is False
    unsorted = create_container([1.0, 2.0, 2.0, 1.0], pytnl._containers.Vector_float)
    assert pytnl.algorithms.isAscending(unsorted) is False
    assert pytnl.algorithms.isDescending(unsorted) is False
    constant = create_container([3.0, 3.0, 3.0], pytnl._containers.Vector_float)
    assert pytnl.algorithms.isAscending(constant) is True
    assert pytnl.algorithms.isDescending(constant) is True


def test_sort_bool() -> None:
    b = create_container([True, False, True, False, False], pytnl._containers.Array_bool)
    pytnl.algorithms.ascendingSort(b)
    assert to_elements(b, 5) == [False, False, False, True, True]
    assert pytnl.algorithms.isAscending(b) is True
    pytnl.algorithms.descendingSort(b)
    assert to_elements(b, 5) == [True, True, False, False, False]
    assert pytnl.algorithms.isDescending(b) is True
    pytnl.algorithms.sort(b, functionals.Less())
    assert to_elements(b, 5) == [False, False, False, True, True]
    b2 = create_container([False, True, True], pytnl._containers.Array_bool)
    assert pytnl.algorithms.isAscending(b2) is True
    assert pytnl.algorithms.isSorted(b2, functionals.Greater()) is False


def test_sort_extreme_integers() -> None:
    elements = [2**63 - 1, -(2**63), 0, -1, 1, 2**62, -(2**62)]
    v = create_container(elements, pytnl._containers.Vector_int)
    pytnl.algorithms.ascendingSort(v)
    assert to_elements(v, len(elements)) == sorted(elements)
    pytnl.algorithms.descendingSort(v)
    assert to_elements(v, len(elements)) == sorted(elements, reverse=True)
    assert pytnl.algorithms.isDescending(v) is True


def test_sort_subrange_view() -> None:
    elements = [5.0, 3.0, 8.0, 1.0, 9.0, 2.0, 7.0, 4.0, 6.0, 0.0]
    v = create_container(elements, pytnl._containers.Vector_float)
    view = v.getView(2, 7)
    pytnl.algorithms.ascendingSort(view)
    # only the view range is sorted, the elements outside are left untouched
    assert to_elements(v, 10) == [5.0, 3.0, *sorted(elements[2:7]), 4.0, 6.0, 0.0]
    assert pytnl.algorithms.isAscending(view) is True
    assert pytnl.algorithms.isAscending(v) is False
    # the checks work on const subrange views as well
    assert pytnl.algorithms.isAscending(v.getConstView(2, 7)) is True
    assert pytnl.algorithms.isAscending(v.getConstView(0, 4)) is False
    pytnl.algorithms.descendingSort(view)
    assert to_elements(v, 10) == [5.0, 3.0, *sorted(elements[2:7], reverse=True), 4.0, 6.0, 0.0]
    assert pytnl.algorithms.isSorted(view, functionals.Greater()) is True


def test_sort_result_types() -> None:
    v = create_container([2.0, 1.0], pytnl._containers.Vector_float)
    assert call_unchecked(pytnl.algorithms.ascendingSort, v) is None
    assert isinstance(pytnl.algorithms.isAscending(v), bool)
    assert isinstance(pytnl.algorithms.isDescending(v), bool)
    assert isinstance(pytnl.algorithms.isSorted(v, functionals.Less()), bool)


def test_sort_concrete_container_calls() -> None:
    # the sort functions are callable with concrete container types (checked statically) and
    # return None or bool as annotated (verified by the type checkers)
    v = create_container([2.0, 1.0], pytnl._containers.Vector_float)
    pytnl.algorithms.ascendingSort(v)
    assert to_elements(v, 2) == [1.0, 2.0]
    pytnl.algorithms.descendingSort(v)
    assert to_elements(v, 2) == [2.0, 1.0]
    pytnl.algorithms.sort(v, functionals.Less())
    assert to_elements(v, 2) == [1.0, 2.0]
    pytnl.algorithms.sort(v, functionals.Greater())
    assert to_elements(v, 2) == [2.0, 1.0]
    assert pytnl.algorithms.isAscending(v) is False
    assert pytnl.algorithms.isDescending(v) is True
    assert pytnl.algorithms.isSorted(v, functionals.Less()) is False
    assert pytnl.algorithms.isSorted(v, functionals.Greater()) is True
    pytnl.algorithms.ascendingSort(v.getView())
    assert pytnl.algorithms.isAscending(v.getView()) is True
    assert pytnl.algorithms.isAscending(v.getConstView()) is True


def test_sort_large_containers() -> None:
    # the host sort is serial (STLSort), but the sortedness checks use the parallel
    # reduction, which splits into multiple OpenMP blocks above 1024 elements
    size = 4096
    elements = [float(i % 97) for i in range(size)]
    v = create_container(elements, pytnl._containers.Vector_float)
    assert pytnl.algorithms.isAscending(v) is False
    pytnl.algorithms.ascendingSort(v)
    assert to_elements(v, size) == sorted(elements)
    assert pytnl.algorithms.isAscending(v) is True
    pytnl.algorithms.descendingSort(v)
    assert to_elements(v, size) == sorted(elements, reverse=True)
    assert pytnl.algorithms.isDescending(v) is True
    assert pytnl.algorithms.isSorted(v, functionals.Greater()) is True

    int_elements = [(i * 2654435761) % 10007 - 5000 for i in range(size)]
    vi = create_container(int_elements, pytnl._containers.Vector_int)
    pytnl.algorithms.sort(vi, functionals.Less())
    assert to_elements(vi, size) == sorted(int_elements)
    pytnl.algorithms.sort(vi, functionals.Greater())
    assert to_elements(vi, size) == sorted(int_elements, reverse=True)


# ----------------------
# Sort: error handling
# ----------------------


def test_sort_const_view_rejected() -> None:
    v = create_container([1.0, 2.0], pytnl._containers.Vector_float)
    const_view = v.getConstView()
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.ascendingSort, const_view)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.descendingSort, const_view)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.sort, const_view, functionals.Less())


def test_sort_unsupported_combinations() -> None:
    vc = pytnl._containers.Vector_complex(2)
    vf = pytnl._containers.Vector_float(2)
    # complex values have no ordering, so they cannot be sorted or checked
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.ascendingSort, vc)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.descendingSort, vc)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.sort, vc, functionals.Less())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.isSorted, vc, functionals.Less())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.isAscending, vc)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.isDescending, vc)
    # only the comparison function objects are valid comparators
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.sort, vf, functionals.Plus())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.sort, vf, functionals.Min())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.isSorted, vf, functionals.Plus())
    with pytest.raises(TypeError):
        # the comparator must be an instance, not the class
        call_unchecked(pytnl.algorithms.sort, vf, functionals.Less)


def test_sort_dispatch_errors() -> None:
    v = pytnl._containers.Vector_float(2)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.ascendingSort, [1.0, 2.0])
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.descendingSort, [1.0, 2.0])
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.sort, v, "less")
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.isAscending, [1.0, 2.0])
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.isSorted, v, "less")


def test_sort_unsupported_containers() -> None:
    static = pytnl._containers.StaticVector_3_float([3.0, 1.0, 2.0])
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.ascendingSort, static)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.descendingSort, static)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.sort, static, functionals.Less())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.isAscending, static)
    # NDArray containers are not supported, not even 1D ones
    nd1 = pytnl._containers.NDArray_1_int()
    nd1.setSizes(3)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.ascendingSort, nd1)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.isAscending, nd1)
    # DistributedArray containers are not supported either
    da = pytnl._containers.DistributedArray_int()
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.ascendingSort, da)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.sort, da, functionals.Greater())
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.isAscending, da)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.algorithms.isSorted, da, functionals.Less())


def test_alias_types_runtime_safe() -> None:
    for name in (
        "_BoolArray",
        "_IntArray",
        "_FloatArray",
        "_ComplexArray",
        "_HostBoolArray",
        "_HostIntArray",
        "_HostFloatArray",
        "_HostComplexArray",
        "_MutableBoolArray",
        "_MutableIntArray",
        "_MutableFloatArray",
        "_MutableComplexArray",
        "_HostMutableBoolArray",
        "_HostMutableIntArray",
        "_HostMutableFloatArray",
        "_HostMutableComplexArray",
    ):
        alias = cast(TypeAliasType, getattr(pytnl.algorithms, name))
        assert alias.__value__ is not None
