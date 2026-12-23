#pragma once

#include <pytnl/pytnl.h>

#include <TNL/Algorithms/sort.h>
#include <TNL/Functional.h>

// NOTE: ViewType is TNL::Containers::ArrayView< Value, Device, IndexType > where Value may be
// const. Python Array, Vector, VectorView and their const variants are accepted through
// nanobind's implicit conversion to the matching ArrayView type (via Python inheritance and
// the init_implicit constructor registered on the view classes), so only the view types must
// be bound explicitly. The sorting functions (ascendingSort, descendingSort, sort) sort the
// array in-place, so they are bound only for mutable views - read-only arguments are rejected
// with a TypeError. The comparator must be one of the comparison function objects from
// TNL/Functional.h (Less or Greater) - it must induce a strict weak ordering, so LessEqual and
// GreaterEqual are not supported, and neither are arbitrary Python callables (they could not be
// dispatched to the sorting kernels, especially on CUDA). Consequently, float arrays containing
// NaN are not supported: comparisons with NaN are always false, so the comparators would not
// induce the strict weak ordering which the sorting algorithms (std::sort on Host, CUB merge
// sort on Cuda) require. The TNL default sorter is used (STLSort on Host, CUBMergeSort on
// Cuda); the sort is not guaranteed to be stable. The index-based sort overload with compare
// and swap lambdas is not bound, because it requires user callbacks for both operations.

// Defines the "ascendingSort" and "descendingSort" functions for the given mutable view type.
template< typename ViewType >
void
def_ascending_descending_sort( nb::module_& m )
{
   m.def(
      "ascendingSort",
      []( const ViewType& view )
      {
         // a local copy of the view makes it mutable (TNL takes the array by a non-const reference)
         ViewType array = view;
         TNL::Algorithms::ascendingSort( array );
      } );

   m.def(
      "descendingSort",
      []( const ViewType& view )
      {
         // a local copy of the view makes it mutable (TNL takes the array by a non-const reference)
         ViewType array = view;
         TNL::Algorithms::descendingSort( array );
      } );
}

// Defines the "sort" overloads for the given mutable view type, according to its value type:
// only arithmetic (non-complex) value types can be sorted, since sorting requires an ordering.
// Compare is one of the comparison function objects which induce a strict weak ordering.
template< typename ViewType, typename Compare >
void
def_sort( nb::module_& m )
{
   m.def(
      "sort",
      []( const ViewType& view, const Compare& compare )
      {
         // a local copy of the view makes it mutable (TNL takes the array by a non-const reference)
         ViewType array = view;
         TNL::Algorithms::sort( array, compare );
      } );
}

// Defines the "isSorted" overload for the given view type and comparator. The view funnels
// through getConstView(), like in reduce_functions.h, so the reduction kernel behind isSorted
// is instantiated only once per (value type, comparator) combination.
template< typename ViewType, typename Compare >
void
def_is_sorted( nb::module_& m )
{
   m.def(
      "isSorted",
      []( const ViewType& view, const Compare& compare )
      {
         return TNL::Algorithms::isSorted( view.getConstView(), compare );
      } );
}

// Defines the "isAscending" and "isDescending" functions for the given view type. The views
// funnel through getConstView(), like the isSorted overloads, so they share the reduction
// kernels with the matching isSorted calls.
template< typename ViewType >
void
def_is_ascending_descending( nb::module_& m )
{
   m.def(
      "isAscending",
      []( const ViewType& view )
      {
         return TNL::Algorithms::isAscending( view.getConstView() );
      } );

   m.def(
      "isDescending",
      []( const ViewType& view )
      {
         return TNL::Algorithms::isDescending( view.getConstView() );
      } );
}

// Defines all sorting functions ("ascendingSort", "descendingSort", "sort") supported by the
// given mutable view type. Sorting requires an ordering of the value type, so only arithmetic
// (non-complex) value types are supported - complex containers have no matching overload and
// are rejected with a TypeError. The comparators are restricted to Less and Greater, which
// induce a strict weak ordering (LessEqual and GreaterEqual would violate the strictness
// required by the sorting algorithms).
template< typename ViewType >
void
def_sort_functions( nb::module_& m )
{
   using ValueType = std::remove_const_t< typename ViewType::ValueType >;
   static_assert( ! std::is_const_v< typename ViewType::ValueType >, "sorting requires a mutable view" );
   static_assert( std::is_arithmetic_v< ValueType >, "sorting requires an arithmetic value type" );

   def_ascending_descending_sort< ViewType >( m );
   def_sort< ViewType, TNL::Less >( m );
   def_sort< ViewType, TNL::Greater >( m );
}

// Defines all sortedness-check functions ("isSorted", "isAscending", "isDescending") supported
// by the given view type. Unlike the sorting functions, the checks accept also const views -
// the mutable and const overloads funnel into the same const-view kernels. Like sorting, the
// checks require an arithmetic (non-complex) value type.
template< typename ViewType >
void
def_is_sorted_functions( nb::module_& m )
{
   using ValueType = std::remove_const_t< typename ViewType::ValueType >;
   static_assert( std::is_arithmetic_v< ValueType >, "checking sortedness requires an arithmetic value type" );

   def_is_sorted< ViewType, TNL::Less >( m );
   def_is_sorted< ViewType, TNL::Greater >( m );
   def_is_ascending_descending< ViewType >( m );
}
