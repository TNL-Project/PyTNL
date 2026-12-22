# mypy: disable-error-code="import-not-found, no-any-unimported, no-untyped-call, unused-ignore"
# pyright: standard
# pyright: reportMissingImports=information
# pyright: reportIndexIssue=none

import copy
import math
import sys
from collections.abc import Callable, Collection
from typing import TYPE_CHECKING, TypeVar, cast

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

import pytnl.containers
from pytnl.devices import Cuda

if TYPE_CHECKING:
    import pytnl._containers_cuda as _containers_cuda
else:
    _containers_cuda = pytest.importorskip("pytnl._containers_cuda")

# ----------------------
# Configuration
# ----------------------

# Mark all tests in this module
pytestmark = pytest.mark.cuda

# Type variables constraining the vector types
V = TypeVar(
    "V",
    _containers_cuda.Vector_int,
    _containers_cuda.Vector_float,
    _containers_cuda.Vector_complex,
)
Vreal = TypeVar(
    "Vreal",
    _containers_cuda.Vector_int,
    _containers_cuda.Vector_float,
)
type Vint = _containers_cuda.Vector_int

# List of vector types to test
vector_types = V.__constraints__
real_vector_types = Vreal.__constraints__


# ----------------------
# Helper Functions
# ----------------------


def create_vector(data: Collection[int | float | complex], vector_type: type[V]) -> V:
    """Create a vector of the given type from a list of values."""
    v = vector_type(len(data))
    for i, val in enumerate(data):
        v[i] = val  # type: ignore[assignment]
    return v


def call_unchecked(func: Callable[..., object], *args: object) -> object:
    """Call a container function bypassing static typing checks, e.g. to verify runtime dispatch errors."""
    return func(*args)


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


def element_strategy(vector_type: type[V]) -> st.SearchStrategy[int | float | complex]:
    """Return appropriate data strategy for the given vector type."""
    if vector_type.ValueType is int:
        # lower limits because C++ uses int64_t for IndexType and we test even multiplication
        return st.integers(min_value=-(2**31), max_value=2**31)
    elif vector_type.ValueType is float:
        return st.floats(allow_nan=False, allow_infinity=False)
    else:
        return complex_numbers()


def real_element_strategy(vector_type: type[Vreal]) -> st.SearchStrategy[int | float]:
    """Return appropriate data strategy for the given real vector type, narrowed for tests parametrized only over real vector types."""
    if vector_type.ValueType is int:
        return st.integers(min_value=-(2**31), max_value=2**31)
    else:
        return st.floats(allow_nan=False, allow_infinity=False)


def bounded_element_strategy(vector_type: type[V], max_abs: float) -> st.SearchStrategy[int | float | complex]:
    """Return a bounded data strategy for the given vector type, to keep sums, products and norms well within the numeric limits."""
    if vector_type.ValueType is int:
        return st.integers(min_value=-int(max_abs), max_value=int(max_abs))
    elif vector_type.ValueType is float:
        return st.floats(min_value=-max_abs, max_value=max_abs, allow_nan=False, allow_infinity=False)
    else:
        return bounded_complex_numbers(max_abs)


@st.composite
def vector_strategy(draw: st.DrawFn, vector_type: type[V]) -> V:
    """Generate a vector of the given type."""
    data = draw(st.lists(element_strategy(vector_type), max_size=20))
    return create_vector(data, vector_type)


@st.composite
def vector_pair_strategy(draw: st.DrawFn, vector_type: type[V]) -> tuple[V, V]:
    """Generate two vectors of the same size and type."""
    data1 = draw(st.lists(element_strategy(vector_type), max_size=20))
    data2 = draw(st.lists(element_strategy(vector_type), min_size=len(data1), max_size=len(data1)))
    return create_vector(data1, vector_type), create_vector(data2, vector_type)


@st.composite
def vector_scalar_strategy(draw: st.DrawFn, vector_type: type[V]) -> tuple[V, int | float | complex]:
    """Generate a vector and a scalar of the same type."""
    v = draw(vector_strategy(vector_type))
    s = draw(element_strategy(vector_type))
    return v, s


@st.composite
def bounded_float_vector_strategy(draw: st.DrawFn, min_value: float, max_value: float) -> _containers_cuda.Vector_float:
    """Generate a Vector_float with elements from the given interval, for functions with a restricted mathematical domain."""
    data = draw(st.lists(st.floats(min_value=min_value, max_value=max_value, allow_nan=False, allow_infinity=False), max_size=20))
    return create_vector(data, _containers_cuda.Vector_float)


# ----------------------
# Basic Properties
# ----------------------


def test_typedefs() -> None:
    for vector_type in vector_types:
        assert vector_type.IndexType is int

    assert pytnl.containers.Vector[complex, Cuda].ValueType is complex
    assert pytnl.containers.Vector[float, Cuda].ValueType is float
    assert pytnl.containers.Vector[int, Cuda].ValueType is int

    assert pytnl.containers.Vector[complex, Cuda].RealType is complex
    assert pytnl.containers.Vector[float, Cuda].RealType is float
    assert pytnl.containers.Vector[int, Cuda].RealType is int


@pytest.mark.parametrize("vector_type", vector_types)
@given(size=st.integers(min_value=0, max_value=2**10))
def test_init(vector_type: type[V], size: int) -> None:
    v = vector_type(size)
    assert v.getSize() == size


@pytest.mark.parametrize("vector_type", vector_types)
@given(size=st.integers(min_value=-(2**10), max_value=-1))
def test_negative_size(vector_type: type[V], size: int) -> None:
    with pytest.raises(ValueError):
        vector_type(size)


@pytest.mark.parametrize("vector_type", vector_types)
@given(size=st.integers(min_value=0, max_value=2**10))
def test_square_brackets(vector_type: type[V], size: int) -> None:
    v = vector_type(size)
    for i in range(size):
        v[i] = i
    for i in range(size):
        assert v[i] == i


@pytest.mark.parametrize("vector_type", vector_types)
@given(size=st.integers(min_value=0, max_value=2**10))
def test_assign(vector_type: type[V], size: int) -> None:
    v1 = vector_type(size)
    for i in range(size):
        v1[i] = i
    v2 = vector_type()
    v2.assign(v1)
    assert v1 is not v2
    assert v1 == v2
    if size > 0:
        v2[0] = 99
        assert v1 != v2


# ----------------------
# Copy and Deepcopy
# ----------------------


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_copy(vector_type: type[V], data: st.DataObject) -> None:
    v = data.draw(vector_strategy(vector_type))
    v_copy = copy.copy(v)
    assert v == v_copy
    if v.getSize() > 0:
        v_copy[0] = -v_copy[0] or 1  # pyright: ignore[reportArgumentType, reportCallIssue]
        assert v_copy != v


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_deepcopy(vector_type: type[V], data: st.DataObject) -> None:
    v = data.draw(vector_strategy(vector_type))
    v_copy = copy.deepcopy(v)
    assert v == v_copy
    if v.getSize() > 0:
        v_copy[0] = -v_copy[0] or 1  # pyright: ignore[reportArgumentType, reportCallIssue]
        assert v_copy != v


# ----------------------
# Unary Operators
# ----------------------


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_unary_plus(vector_type: type[V], data: st.DataObject) -> None:
    v = data.draw(vector_strategy(vector_type))
    v2 = +v
    for i in range(v.getSize()):
        assert v2[i] == +v[i]


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_unary_minus(vector_type: type[V], data: st.DataObject) -> None:
    v = data.draw(vector_strategy(vector_type))
    v2 = -v
    for i in range(v.getSize()):
        assert v2[i] == -v[i]


# ----------------------
# Vector OP Vector
# ----------------------


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_vector_plus_vector(vector_type: type[V], data: st.DataObject) -> None:
    v1, v2 = data.draw(vector_pair_strategy(vector_type))
    v3 = v1 + v2
    for i in range(v1.getSize()):
        assert v3[i] == v1[i] + v2[i]


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_vector_minus_vector(vector_type: type[V], data: st.DataObject) -> None:
    v1, v2 = data.draw(vector_pair_strategy(vector_type))
    v3 = v1 - v2
    for i in range(v1.getSize()):
        assert v3[i] == v1[i] - v2[i]


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_vector_mult_vector(vector_type: type[V], data: st.DataObject) -> None:
    v1, v2 = data.draw(vector_pair_strategy(vector_type))
    v3 = v1 * v2
    for i in range(v1.getSize()):
        assert v3[i] == pytest.approx(v1[i] * v2[i])  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_vector_div_vector(vector_type: type[V], data: st.DataObject) -> None:
    v1, v2 = data.draw(vector_pair_strategy(vector_type))
    for i in range(v2.getSize()):
        if v2[i] == 0:
            assume(False)
    v3 = v1 / v2
    for i in range(v1.getSize()):
        if vector_type.RealType is int:
            # GOTCHA: Python rounds to the next lower integer (floor), whereas C++ rounds towards zero (trunc)
            assert v3[i] == math.trunc(v1[i] / v2[i])  # type: ignore[arg-type]
        else:
            assert v3[i] == pytest.approx(v1[i] / v2[i])  # pyright: ignore[reportUnknownMemberType]


# ----------------------
# Vector OP Scalar
# ----------------------


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_vector_plus_scalar(vector_type: type[V], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    v2 = v + s  # type: ignore[operator]
    for i in range(v.getSize()):
        assert v2[i] == v[i] + s


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_vector_minus_scalar(vector_type: type[V], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    v2 = v - s  # type: ignore[operator]
    for i in range(v.getSize()):
        assert v2[i] == v[i] - s


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_vector_mult_scalar(vector_type: type[V], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    v2 = v * s  # type: ignore[operator]
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(v[i] * s)  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_vector_div_scalar(vector_type: type[V], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    if s == 0:
        assume(False)
    v2 = v / s  # type: ignore[operator]
    for i in range(v.getSize()):
        if vector_type.RealType is int:
            # GOTCHA: Python rounds to the next lower integer (floor), whereas C++ rounds towards zero (trunc)
            assert v2[i] == math.trunc(v[i] / s)  # type: ignore[arg-type]
        else:
            assert v2[i] == pytest.approx(v[i] / s)  # pyright: ignore[reportUnknownMemberType]


# ----------------------
# Scalar OP Vector
# ----------------------


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_scalar_plus_vector(vector_type: type[V], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    v2 = s + v  # type: ignore[operator]
    for i in range(v.getSize()):
        assert v2[i] == s + v[i]


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_scalar_minus_vector(vector_type: type[V], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    v2 = s - v  # type: ignore[operator]
    for i in range(v.getSize()):
        assert v2[i] == s - v[i]


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_scalar_mult_vector(vector_type: type[V], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    v2 = s * v  # type: ignore[operator]
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(s * v[i])  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_scalar_div_vector(vector_type: type[V], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    for i in range(v.getSize()):
        if v[i] == 0:
            assume(False)
    v2 = s / v  # type: ignore[operator]
    for i in range(v.getSize()):
        if vector_type.RealType is int:
            # GOTCHA: Python rounds to the next lower integer (floor), whereas C++ rounds towards zero (trunc)
            assert v2[i] == math.trunc(s / v[i])  # type: ignore[arg-type]
        else:
            assert v2[i] == pytest.approx(s / v[i])  # pyright: ignore[reportUnknownMemberType]


# ----------------------
# Modulo Tests (Only for Vector_int)
# ----------------------


@pytest.mark.parametrize("vector_type", [t for t in vector_types if t.ValueType is int])
@given(data=st.data())
def test_vector_modulo_vector(vector_type: type[Vint], data: st.DataObject) -> None:
    v1, v2 = data.draw(vector_pair_strategy(vector_type))
    for i in range(v2.getSize()):
        if v2[i] == 0:
            assume(False)
    v3 = v1 % v2
    for i in range(v1.getSize()):
        # GOTCHA: Python uses the sign of the divisor, whereas C++ uses the sign of the dividend
        # assert v3[i] == v1[i] % v2[i]
        assert v3[i] == int(math.fmod(v1[i], v2[i]))


@pytest.mark.parametrize("vector_type", [t for t in vector_types if t.ValueType is int])
@given(data=st.data())
def test_vector_modulo_scalar(vector_type: type[Vint], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    if s == 0:
        assume(False)
    assert isinstance(s, int)
    v2 = v % s
    for i in range(v.getSize()):
        # GOTCHA: Python uses the sign of the divisor, whereas C++ uses the sign of the dividend
        # assert v2[i] == v[i] % s
        assert v2[i] == int(math.fmod(v[i], s))


@pytest.mark.parametrize("vector_type", [t for t in vector_types if t.ValueType is int])
@given(data=st.data())
def test_scalar_modulo_vector(vector_type: type[Vint], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    for i in range(v.getSize()):
        if v[i] == 0:
            assume(False)
    assert isinstance(s, int)
    v2 = s % v
    for i in range(v.getSize()):
        # GOTCHA: Python uses the sign of the divisor, whereas C++ uses the sign of the dividend
        # assert v2[i] == s % v[i]
        assert v2[i] == int(math.fmod(s, v[i]))


# ----------------------
# In-place Vector OP= Vector
# ----------------------


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_iadd_vector(vector_type: type[V], data: st.DataObject) -> None:
    v1, v2 = data.draw(vector_pair_strategy(vector_type))
    original_v1 = copy.deepcopy(v1)
    v1 += v2
    for i in range(v1.getSize()):
        assert v1[i] == original_v1[i] + v2[i]


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_isub_vector(vector_type: type[V], data: st.DataObject) -> None:
    v1, v2 = data.draw(vector_pair_strategy(vector_type))
    original_v1 = copy.deepcopy(v1)
    v1 -= v2
    for i in range(v1.getSize()):
        assert v1[i] == original_v1[i] - v2[i]


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_imul_vector(vector_type: type[V], data: st.DataObject) -> None:
    v1, v2 = data.draw(vector_pair_strategy(vector_type))
    original_v1 = copy.deepcopy(v1)
    v1 *= v2
    for i in range(v1.getSize()):
        assert v1[i] == pytest.approx(original_v1[i] * v2[i])  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_idiv_vector(vector_type: type[V], data: st.DataObject) -> None:
    v1, v2 = data.draw(vector_pair_strategy(vector_type))
    for i in range(v2.getSize()):
        if v2[i] == 0:
            assume(False)
    original_v1 = copy.deepcopy(v1)
    v1 /= v2
    for i in range(v1.getSize()):
        if vector_type.RealType is int:
            # GOTCHA: Python rounds to the next lower integer (floor), whereas C++ rounds towards zero (trunc)
            assert v1[i] == math.trunc(original_v1[i] / v2[i])  # type: ignore[arg-type]
        else:
            assert v1[i] == pytest.approx(original_v1[i] / v2[i])  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize("vector_type", [t for t in vector_types if t.ValueType is int])
@given(data=st.data())
def test_imod_vector(vector_type: type[Vint], data: st.DataObject) -> None:
    v1, v2 = data.draw(vector_pair_strategy(vector_type))
    for i in range(v2.getSize()):
        if v2[i] == 0:
            assume(False)
    original_v1 = copy.deepcopy(v1)
    v1 %= v2
    for i in range(v1.getSize()):
        # GOTCHA: Python uses the sign of the divisor, whereas C++ uses the sign of the dividend
        # assert v3[i] == v1[i] % v2[i]
        assert v1[i] == int(math.fmod(original_v1[i], v2[i]))


# ----------------------
# In-place Vector OP= Scalar
# ----------------------


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_iadd_scalar(vector_type: type[V], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    original_v = copy.deepcopy(v)
    v += s  # type: ignore[arg-type]
    # workaround for pyright: the assignment makes the type of v partially unknown
    v = cast(V, v)  # type: ignore[redundant-cast]
    for i in range(v.getSize()):
        assert v[i] == original_v[i] + s


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_isub_scalar(vector_type: type[V], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    original_v = copy.deepcopy(v)
    v -= s  # type: ignore[arg-type]
    # workaround for pyright: the assignment makes the type of v partially unknown
    v = cast(V, v)  # type: ignore[redundant-cast]
    for i in range(v.getSize()):
        assert v[i] == original_v[i] - s


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_imul_scalar(vector_type: type[V], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    original_v = copy.deepcopy(v)
    v *= s  # type: ignore[arg-type]
    # workaround for pyright: the assignment makes the type of v partially unknown
    v = cast(V, v)  # type: ignore[redundant-cast]
    for i in range(v.getSize()):
        assert v[i] == pytest.approx(original_v[i] * s)  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_idiv_scalar(vector_type: type[V], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    if s == 0:
        assume(False)
    original_v = copy.deepcopy(v)
    v /= s  # type: ignore[operator]
    # workaround for pyright: the assignment makes the type of v partially unknown
    v = cast(V, v)  # type: ignore[redundant-cast]
    for i in range(v.getSize()):
        if vector_type.RealType is int:
            # GOTCHA: Python rounds to the next lower integer (floor), whereas C++ rounds towards zero (trunc)
            assert v[i] == math.trunc(original_v[i] / s)  # type: ignore[arg-type]
        else:
            assert v[i] == pytest.approx(original_v[i] / s)  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize("vector_type", [t for t in vector_types if t.ValueType is int])
@given(data=st.data())
def test_imod_scalar(vector_type: type[Vint], data: st.DataObject) -> None:
    v, s = data.draw(vector_scalar_strategy(vector_type))
    if s == 0:
        assume(False)
    original_v = copy.deepcopy(v)
    assert isinstance(s, int)
    v %= s
    for i in range(v.getSize()):
        # GOTCHA: Python uses the sign of the divisor, whereas C++ uses the sign of the dividend
        # assert v3[i] == v1[i] % v2[i]
        assert v[i] == int(math.fmod(original_v[i], s))


# ----------------------
# Comparison operators
# ----------------------


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_vector_eq(vector_type: type[V], data: st.DataObject) -> None:
    size = data.draw(st.integers(min_value=0, max_value=20))
    elements1 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    elements2 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    v1 = create_vector(elements1, vector_type)
    v2 = create_vector(elements2, vector_type)
    assert (v1 == v2) == (elements1 == elements2)


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_vector_ne(vector_type: type[V], data: st.DataObject) -> None:
    size = data.draw(st.integers(min_value=0, max_value=20))
    elements1 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    elements2 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    v1 = create_vector(elements1, vector_type)
    v2 = create_vector(elements2, vector_type)
    assert (v1 != v2) == (elements1 != elements2)


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_vector_lt(vector_type: type[Vreal], data: st.DataObject) -> None:
    size = data.draw(st.integers(min_value=0, max_value=20))
    elements1 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    elements2 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    v1 = create_vector(elements1, vector_type)
    v2 = create_vector(elements2, vector_type)
    assert (v1 < v2) == (elements1 < elements2)


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_vector_le(vector_type: type[Vreal], data: st.DataObject) -> None:
    size = data.draw(st.integers(min_value=0, max_value=20))
    elements1 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    elements2 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    v1 = create_vector(elements1, vector_type)
    v2 = create_vector(elements2, vector_type)
    assert (v1 <= v2) == (elements1 <= elements2)


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_vector_gt(vector_type: type[Vreal], data: st.DataObject) -> None:
    size = data.draw(st.integers(min_value=0, max_value=20))
    elements1 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    elements2 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    v1 = create_vector(elements1, vector_type)
    v2 = create_vector(elements2, vector_type)
    assert (v1 > v2) == (elements1 > elements2)


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_vector_ge(vector_type: type[Vreal], data: st.DataObject) -> None:
    size = data.draw(st.integers(min_value=0, max_value=20))
    elements1 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    elements2 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    v1 = create_vector(elements1, vector_type)
    v2 = create_vector(elements2, vector_type)
    assert (v1 >= v2) == (elements1 >= elements2)


# ----------------------
# Slicing with operators
# ----------------------


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_slicing(vector_type: type[V], data: st.DataObject) -> None:
    size = data.draw(st.integers(min_value=0, max_value=20))
    elements1 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    elements2 = data.draw(st.lists(element_strategy(vector_type), min_size=size, max_size=size))
    v1 = create_vector(elements1, vector_type)
    v2 = create_vector(elements2, vector_type)
    v1[0 : size // 2] += 0 * v2[0 : size // 2] - v1[0 : size // 2]  # pyright: ignore[reportArgumentType,reportCallIssue]
    for i in range(size):
        if i < size // 2:
            assert v1[i] == 0
        else:
            assert v1[i] == elements1[i]


# ----------------------
# Functions
# ----------------------


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_abs(vector_type: type[V], data: st.DataObject) -> None:
    v = data.draw(vector_strategy(vector_type))
    v2 = abs(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(abs(v[i]))  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_floor(vector_type: type[Vreal], data: st.DataObject) -> None:
    v = data.draw(vector_strategy(vector_type))
    v2 = math.floor(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == math.floor(v[i])


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_ceil(vector_type: type[Vreal], data: st.DataObject) -> None:
    v = data.draw(vector_strategy(vector_type))
    v2 = math.ceil(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == math.ceil(v[i])


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_sign(vector_type: type[Vreal], data: st.DataObject) -> None:
    v = data.draw(vector_strategy(vector_type))
    v2 = pytnl.containers.sign(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        if v[i] < 0:
            assert v2[i] == -1
        elif v[i] > 0:
            assert v2[i] == 1
        else:
            assert v2[i] == 0


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_minimum(vector_type: type[Vreal], data: st.DataObject) -> None:
    v1, v2 = data.draw(vector_pair_strategy(vector_type))
    v3 = pytnl.containers.minimum(v1, v2)  # pyright: ignore[reportCallIssue, reportArgumentType]
    assert isinstance(v3, vector_type)
    for i in range(v1.getSize()):
        assert v3[i] == min(v1[i], v2[i])


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_maximum(vector_type: type[Vreal], data: st.DataObject) -> None:
    v1, v2 = data.draw(vector_pair_strategy(vector_type))
    v3 = pytnl.containers.maximum(v1, v2)  # pyright: ignore[reportCallIssue, reportArgumentType]
    assert isinstance(v3, vector_type)
    for i in range(v1.getSize()):
        assert v3[i] == max(v1[i], v2[i])


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_minimum_scalar(vector_type: type[Vreal], data: st.DataObject) -> None:
    elements = data.draw(st.lists(real_element_strategy(vector_type), max_size=20))
    v = create_vector(elements, vector_type)
    scalar = data.draw(real_element_strategy(vector_type))
    v_left = cast(Vreal, call_unchecked(pytnl.containers.minimum, v, scalar))
    v_right = cast(Vreal, call_unchecked(pytnl.containers.minimum, scalar, v))
    assert isinstance(v_left, vector_type)
    assert isinstance(v_right, vector_type)
    for i in range(v.getSize()):
        assert v_left[i] == min(v[i], scalar)
        assert v_right[i] == min(scalar, v[i])


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_maximum_scalar(vector_type: type[Vreal], data: st.DataObject) -> None:
    elements = data.draw(st.lists(real_element_strategy(vector_type), max_size=20))
    v = create_vector(elements, vector_type)
    scalar = data.draw(real_element_strategy(vector_type))
    v_left = cast(Vreal, call_unchecked(pytnl.containers.maximum, v, scalar))
    v_right = cast(Vreal, call_unchecked(pytnl.containers.maximum, scalar, v))
    assert isinstance(v_left, vector_type)
    assert isinstance(v_right, vector_type)
    for i in range(v.getSize()):
        assert v_left[i] == max(v[i], scalar)
        assert v_right[i] == max(scalar, v[i])


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_sin(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(-10.0, 10.0))
    v2 = pytnl.containers.sin(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.sin(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_cos(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(-10.0, 10.0))
    v2 = pytnl.containers.cos(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.cos(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_tan(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(-10.0, 10.0))
    v2 = pytnl.containers.tan(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.tan(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_asin(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(-1.0, 1.0))
    v2 = pytnl.containers.asin(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.asin(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_acos(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(-1.0, 1.0))
    v2 = pytnl.containers.acos(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.acos(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_atan(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(-10.0, 10.0))
    v2 = pytnl.containers.atan(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.atan(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_sinh(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(-5.0, 5.0))
    v2 = pytnl.containers.sinh(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.sinh(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_cosh(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(-5.0, 5.0))
    v2 = pytnl.containers.cosh(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.cosh(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_tanh(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(-5.0, 5.0))
    v2 = pytnl.containers.tanh(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.tanh(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_asinh(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(-10.0, 10.0))
    v2 = pytnl.containers.asinh(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.asinh(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_acosh(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(1.0, 10.0))
    v2 = pytnl.containers.acosh(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.acosh(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_atanh(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(-0.99, 0.99))
    v2 = pytnl.containers.atanh(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.atanh(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_exp(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(-10.0, 10.0))
    v2 = pytnl.containers.exp(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.exp(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_log(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(1e-6, 1e6))
    v2 = pytnl.containers.log(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.log(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_log10(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(1e-6, 1e6))
    v2 = pytnl.containers.log10(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.log10(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_log2(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(1e-6, 1e6))
    v2 = pytnl.containers.log2(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.log2(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_sqrt(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(0.0, 100.0))
    v2 = pytnl.containers.sqrt(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.sqrt(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_cbrt(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(-100.0, 100.0))
    v2 = pytnl.containers.cbrt(v)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.cbrt(v[i]))


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_float])
@given(data=st.data())
def test_pow(vector_type: type[_containers_cuda.Vector_float], data: st.DataObject) -> None:
    v = data.draw(bounded_float_vector_strategy(0.0, 10.0))
    exponent = data.draw(st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False))
    v2 = pytnl.containers.pow(v, exponent)
    assert isinstance(v2, vector_type)
    for i in range(v.getSize()):
        assert v2[i] == pytest.approx(math.pow(v[i], exponent))


# Vertical functions (reductions returning a scalar or an index)


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_min(vector_type: type[Vreal], data: st.DataObject) -> None:
    elements = data.draw(st.lists(real_element_strategy(vector_type), min_size=1, max_size=20))
    v = create_vector(elements, vector_type)
    assert pytnl.containers.min(v) == min(elements)


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_max(vector_type: type[Vreal], data: st.DataObject) -> None:
    elements = data.draw(st.lists(real_element_strategy(vector_type), min_size=1, max_size=20))
    v = create_vector(elements, vector_type)
    assert pytnl.containers.max(v) == max(elements)


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_argMin(vector_type: type[Vreal], data: st.DataObject) -> None:
    elements = data.draw(st.lists(real_element_strategy(vector_type), min_size=1, max_size=20))
    v = create_vector(elements, vector_type)
    expected_value = min(elements)
    value, index = pytnl.containers.argMin(v)
    assert value == expected_value
    assert index == elements.index(expected_value)


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_argMax(vector_type: type[Vreal], data: st.DataObject) -> None:
    elements = data.draw(st.lists(real_element_strategy(vector_type), min_size=1, max_size=20))
    v = create_vector(elements, vector_type)
    expected_value = max(elements)
    value, index = pytnl.containers.argMax(v)
    assert value == expected_value
    assert index == elements.index(expected_value)


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_sum(vector_type: type[V], data: st.DataObject) -> None:
    elements = data.draw(st.lists(bounded_element_strategy(vector_type, 10.0), max_size=20))
    v = create_vector(elements, vector_type)
    if vector_type.ValueType is int:
        assert pytnl.containers.sum(v) == sum(elements)
    else:
        assert pytnl.containers.sum(v) == pytest.approx(sum(elements))


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_product(vector_type: type[V], data: st.DataObject) -> None:
    elements = data.draw(st.lists(bounded_element_strategy(vector_type, 2.0), max_size=20))
    v = create_vector(elements, vector_type)
    # mypy cannot resolve the math.prod overload for mixed int, float and complex element types
    expected = math.prod(elements)  # type: ignore[arg-type]
    if vector_type.ValueType is int:
        assert pytnl.containers.product(v) == expected
    else:
        assert pytnl.containers.product(v) == pytest.approx(expected)


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_dot(vector_type: type[V], data: st.DataObject) -> None:
    elements1 = data.draw(st.lists(bounded_element_strategy(vector_type, 10.0), max_size=20))
    elements2 = data.draw(st.lists(bounded_element_strategy(vector_type, 10.0), min_size=len(elements1), max_size=len(elements1)))
    v1 = create_vector(elements1, vector_type)
    v2 = create_vector(elements2, vector_type)
    if vector_type.ValueType is complex:
        # dot product of complex vectors is Hermitian: sum(conj(a_i) * b_i)
        expected = sum(x.conjugate() * y for x, y in zip(elements1, elements2))
    else:
        expected = sum(x * y for x, y in zip(elements1, elements2))
    # pyright cannot correlate the two TypeVar arguments with the per-type overloads
    result = pytnl.containers.dot(v1, v2)  # pyright: ignore[reportCallIssue, reportArgumentType]
    if vector_type.ValueType is int:
        assert result == expected
    elif vector_type.ValueType is complex:
        assert isinstance(result, complex)
        assert result == pytest.approx(expected)
    else:
        assert result == pytest.approx(expected)


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_maxNorm(vector_type: type[V], data: st.DataObject) -> None:
    elements = data.draw(st.lists(bounded_element_strategy(vector_type, 10.0), min_size=1, max_size=20))
    v = create_vector(elements, vector_type)
    expected = max(abs(x) for x in elements)
    if vector_type.ValueType is int:
        assert pytnl.containers.maxNorm(v) == expected
    else:
        result = pytnl.containers.maxNorm(v)
        assert isinstance(result, float)
        assert result == pytest.approx(expected)


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_l1Norm(vector_type: type[V], data: st.DataObject) -> None:
    elements = data.draw(st.lists(bounded_element_strategy(vector_type, 10.0), max_size=20))
    v = create_vector(elements, vector_type)
    expected = sum(abs(x) for x in elements)
    if vector_type.ValueType is int:
        assert pytnl.containers.l1Norm(v) == expected
    else:
        result = pytnl.containers.l1Norm(v)
        assert isinstance(result, float)
        assert result == pytest.approx(expected)


@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_l2Norm(vector_type: type[V], data: st.DataObject) -> None:
    elements = data.draw(st.lists(bounded_element_strategy(vector_type, 10.0), max_size=20))
    v = create_vector(elements, vector_type)
    expected = math.sqrt(sum(abs(x) ** 2 for x in elements))
    result = pytnl.containers.l2Norm(v)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
@pytest.mark.parametrize("vector_type", vector_types)
@given(data=st.data())
def test_lpNorm(vector_type: type[V], p: float, data: st.DataObject) -> None:
    elements = data.draw(st.lists(bounded_element_strategy(vector_type, 10.0), max_size=20))
    v = create_vector(elements, vector_type)
    expected = sum(abs(x) ** p for x in elements) ** (1.0 / p)
    result = pytnl.containers.lpNorm(v, p)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_all(vector_type: type[Vreal], data: st.DataObject) -> None:
    elements = data.draw(st.lists(real_element_strategy(vector_type), max_size=20))
    v = create_vector(elements, vector_type)
    assert pytnl.containers.all(v) == all(x != 0 for x in elements)


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_any(vector_type: type[Vreal], data: st.DataObject) -> None:
    elements = data.draw(st.lists(real_element_strategy(vector_type), max_size=20))
    v = create_vector(elements, vector_type)
    assert pytnl.containers.any(v) == any(x != 0 for x in elements)


@pytest.mark.parametrize("vector_type", real_vector_types)
@given(data=st.data())
def test_argAny(vector_type: type[Vreal], data: st.DataObject) -> None:
    elements = data.draw(st.lists(real_element_strategy(vector_type), max_size=20))
    v = create_vector(elements, vector_type)
    found, index = pytnl.containers.argAny(v)
    first_nonzero = next((i for i, x in enumerate(elements) if x != 0), None)
    if first_nonzero is not None:
        assert found is True
        assert index == first_nonzero
    else:
        assert found is False


# ----------------------
# Empty-vector identities
# ----------------------


@pytest.mark.parametrize("vector_type", real_vector_types)
def test_empty_real_functions(vector_type: type[Vreal]) -> None:
    v = vector_type()
    if vector_type.ValueType is int:
        max_value: int | float = 2**63 - 1
        min_value: int | float = -(2**63)
    else:
        max_value = sys.float_info.max
        min_value = -sys.float_info.max
    assert pytnl.containers.min(v) == max_value
    assert pytnl.containers.max(v) == min_value
    assert pytnl.containers.argMin(v) == (max_value, 0)
    assert pytnl.containers.argMax(v) == (min_value, 0)
    assert pytnl.containers.all(v) is True
    assert pytnl.containers.any(v) is False
    assert pytnl.containers.argAny(v) == (False, 0)
    assert pytnl.containers.sum(v) == 0
    assert pytnl.containers.product(v) == 1
    assert call_unchecked(pytnl.containers.dot, v, v) == 0
    assert pytnl.containers.maxNorm(v) == min_value
    assert pytnl.containers.l1Norm(v) == 0
    assert pytnl.containers.l2Norm(v) == 0.0
    for p in (1.0, 2.0, 3.0):
        assert pytnl.containers.lpNorm(v, p) == 0.0


@pytest.mark.parametrize("vector_type", [_containers_cuda.Vector_complex])
def test_empty_complex_functions(vector_type: type[_containers_cuda.Vector_complex]) -> None:
    v = vector_type()
    assert pytnl.containers.sum(v) == 0j
    assert pytnl.containers.product(v) == 1 + 0j
    assert call_unchecked(pytnl.containers.dot, v, v) == 0j
    assert pytnl.containers.maxNorm(v) == -sys.float_info.max
    assert pytnl.containers.l1Norm(v) == 0.0
    assert pytnl.containers.l2Norm(v) == 0.0
    for p in (1.0, 2.0, 3.0):
        assert pytnl.containers.lpNorm(v, p) == 0.0


# ----------------------
# Function dispatch errors
# ----------------------


def test_function_dispatch_errors() -> None:
    float_view = _containers_cuda.Vector_float(2).getView()
    with pytest.raises(TypeError):
        call_unchecked(pytnl.containers.sin, 1)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.containers.min, _containers_cuda.Vector_complex(2))
    with pytest.raises(TypeError):
        call_unchecked(pytnl.containers.sin, float_view)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.containers.minimum, _containers_cuda.Vector_int(2), _containers_cuda.Vector_float(2))
    with pytest.raises(TypeError):
        call_unchecked(pytnl.containers.dot, _containers_cuda.Vector_int(2), _containers_cuda.Vector_float(2))


def test_function_dispatch_mixed_device() -> None:
    host = pytnl.containers.Vector[float](2)
    cuda = _containers_cuda.Vector_float(2)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.containers.minimum, host, cuda)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.containers.maximum, host, cuda)
    with pytest.raises(TypeError):
        call_unchecked(pytnl.containers.dot, host, cuda)


# ----------------------
# Binary function size mismatches
# ----------------------


@pytest.mark.parametrize("vector_type", real_vector_types)
def test_minmax_size_mismatch(vector_type: type[Vreal]) -> None:
    v1 = vector_type(2)
    v2 = vector_type(3)
    with pytest.raises(RuntimeError, match="different sizes"):
        call_unchecked(pytnl.containers.minimum, v1, v2)
    with pytest.raises(RuntimeError, match="different sizes"):
        call_unchecked(pytnl.containers.maximum, v1, v2)


@pytest.mark.parametrize("vector_type", vector_types)
def test_dot_size_mismatch(vector_type: type[V]) -> None:
    v1 = vector_type(2)
    v2 = vector_type(3)
    with pytest.raises(RuntimeError, match="different sizes"):
        call_unchecked(pytnl.containers.dot, v1, v2)


# ----------------------
# Deterministic ties and large vectors
# ----------------------


def test_ties_and_argany() -> None:
    v = create_vector([2.0, 1.0, 1.0, 3.0, 3.0], _containers_cuda.Vector_float)
    assert pytnl.containers.argMin(v) == (1.0, 1)
    assert pytnl.containers.argMax(v) == (3.0, 3)
    nonzero = create_vector([0.0, 0.0, 5.0, 7.0], _containers_cuda.Vector_float)
    assert pytnl.containers.argAny(nonzero) == (True, 2)


def test_large_vector_reductions() -> None:
    size = 1000
    elements = [float(i) for i in range(size)]
    v = create_vector(elements, _containers_cuda.Vector_float)
    assert pytnl.containers.min(v) == 0.0
    assert pytnl.containers.max(v) == float(size - 1)
    assert pytnl.containers.argMin(v) == (0.0, 0)
    assert pytnl.containers.argMax(v) == (float(size - 1), size - 1)
    assert pytnl.containers.sum(v) == pytest.approx(sum(elements))
    assert call_unchecked(pytnl.containers.dot, v, v) == pytest.approx(sum(x * x for x in elements))
    assert pytnl.containers.all(v) is False
    assert pytnl.containers.any(v) is True
