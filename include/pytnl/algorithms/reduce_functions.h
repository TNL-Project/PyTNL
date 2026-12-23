#pragma once

#include <pytnl/pytnl.h>

#include <TNL/Algorithms/reduce.h>
#include <TNL/Functional.h>

// NOTE: ViewType is TNL::Containers::ArrayView< Value, Device, IndexType > where Value may be
// const. Python Array, Vector, VectorView and their const variants are accepted through
// nanobind's implicit conversion to the matching ArrayView type (via Python inheritance and
// the init_implicit constructor registered on the view classes), so only the view types must
// be bound explicitly. Reduction is one of the reduction function objects from TNL/Functional.h.
// The overloads for mutable and const views funnel into the same const-view fetch type, so the
// reduction kernel is instantiated only once per (value type, reduction) combination.

// Defines one overload of the "reduce" function for the given view type and reduction function
// object. The identity element is obtained from the function object, like in the corresponding
// TNL::Algorithms::reduce overload, so an empty input returns the identity.
template< typename ViewType, typename Reduction >
void
def_reduce( nb::module_& m )
{
   m.def(
      "reduce",
      []( const ViewType& view, const Reduction& reduction )
      {
         return TNL::Algorithms::reduce( view.getConstView(), reduction );
      } );
}

// Defines one overload of the "reduceWithArgument" function for the given view type and
// reduction function object with argument (TNL::MinWithArg or TNL::MaxWithArg). Returns a
// (value, index) pair; on ties the lowest index wins. An empty input returns the identity
// element and index 0.
template< typename ViewType, typename Reduction >
void
def_reduce_with_argument( nb::module_& m )
{
   m.def(
      "reduceWithArgument",
      []( const ViewType& view, const Reduction& reduction )
      {
         return TNL::Algorithms::reduceWithArgument( view.getConstView(), reduction );
      } );
}

// Defines the AnyWithArg overload of the "reduceWithArgument" function. The AnyWithArg functor
// combines bool values (it cannot be instantiated with the array's value type directly), so a
// custom fetch lambda tests each element for non-zero, like TNL::argAny does for numeric vectors
// via TNL::cast< bool >. Returns a (found, index) pair for the first nonzero element.
template< typename ViewType >
void
def_any_with_argument( nb::module_& m )
{
   using IndexType = typename ViewType::IndexType;
   using ValueType = std::remove_const_t< typename ViewType::ValueType >;
   m.def(
      "reduceWithArgument",
      []( const ViewType& view, const TNL::AnyWithArg& )
      {
         auto fetch = [ view ] __cuda_callable__( IndexType i )
         {
            return view[ i ] != ValueType{};
         };
         return TNL::Algorithms::reduceWithArgument< typename ViewType::DeviceType >(
            static_cast< IndexType >( 0 ), view.getSize(), fetch, TNL::AnyWithArg{}, false );
      } );
}

// Defines all "reduce" and "reduceWithArgument" overloads supported by the given view type,
// according to its value type:
// - Plus and Multiplies are supported for all value types (on bool arrays they produce int),
// - Min, Max, LogicalAnd, LogicalOr, MinWithArg, MaxWithArg and AnyWithArg require an arithmetic
//   (non-complex) value type,
// - BitAnd, BitOr and BitXor require an integral value type other than bool.
template< typename ViewType >
void
def_reduce_functions( nb::module_& m )
{
   using ValueType = std::remove_const_t< typename ViewType::ValueType >;

   def_reduce< ViewType, TNL::Plus >( m );
   def_reduce< ViewType, TNL::Multiplies >( m );

   if constexpr( std::is_arithmetic_v< ValueType > ) {
      def_reduce< ViewType, TNL::Min >( m );
      def_reduce< ViewType, TNL::Max >( m );
      def_reduce< ViewType, TNL::LogicalAnd >( m );
      def_reduce< ViewType, TNL::LogicalOr >( m );

      def_reduce_with_argument< ViewType, TNL::MinWithArg >( m );
      def_reduce_with_argument< ViewType, TNL::MaxWithArg >( m );
      def_any_with_argument< ViewType >( m );
   }

   if constexpr( std::is_integral_v< ValueType > && ! std::is_same_v< ValueType, bool > ) {
      def_reduce< ViewType, TNL::BitAnd >( m );
      def_reduce< ViewType, TNL::BitOr >( m );
      def_reduce< ViewType, TNL::BitXor >( m );
   }
}
