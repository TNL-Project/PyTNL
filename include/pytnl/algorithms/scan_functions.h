#pragma once

#include <functional>

#include <pytnl/pytnl.h>

#include <TNL/Algorithms/scan.h>
#include <TNL/Functional.h>

// NOTE: InputViewType and OutputViewType are TNL::Containers::ArrayView< Value, Device, IndexType >
// where Value may be const. Python Array, Vector, VectorView and their const variants are accepted
// through nanobind's implicit conversion to the matching ArrayView type (via Python inheritance
// and the init_implicit constructor registered on the view classes). The input overloads funnel
// through getConstView(), like in reduce_functions.h, so the scan kernels are instantiated only
// once per (value type, reduction) combination. The output and the in-place array must be mutable
// views - only non-const view types are bound for them, so read-only arguments are rejected with
// a TypeError. Reduction is one of the reduction function objects from TNL/Functional.h (the
// reductions with argument are not supported by scans). The identity element is obtained from
// the function object, like in the corresponding TNL::Algorithms::scan overload.

// Normalizes the TNL convention "end == 0 means the input size" and checks the input range
// [begin, end). Returns the normalized end.
template< typename Index >
Index
check_scan_range( Index size, Index begin, Index end )
{
   if( end == 0 )
      end = size;
   if( begin < 0 || begin > size )
      throw nb::index_error(
         ( "begin index " + std::to_string( begin ) + " is out-of-bounds for given array with size " + std::to_string( size ) )
            .c_str() );
   if( end < 0 || end > size )
      throw nb::index_error(
         ( "end index " + std::to_string( end ) + " is out-of-bounds for given array with size " + std::to_string( size ) )
            .c_str() );
   if( end < begin )
      throw nb::index_error(
         ( "end index " + std::to_string( end ) + " is smaller than the begin index " + std::to_string( begin ) ).c_str() );
   return end;
}

// Checks that the output array has at least count elements starting at outputBegin.
template< typename Index >
void
check_scan_output_range( Index outputSize, Index outputBegin, Index count )
{
   if( outputBegin < 0 || outputBegin > outputSize )
      throw nb::index_error( ( "outputBegin index " + std::to_string( outputBegin )
                               + " is out-of-bounds for given output array with size " + std::to_string( outputSize ) )
                                .c_str() );
   // outputBegin is in [0, outputSize] here, so the subtraction cannot overflow or go negative
   if( count > outputSize - outputBegin )
      throw nb::index_error( ( "the output array with size " + std::to_string( outputSize ) + " is too small for "
                               + std::to_string( count ) + " elements starting at outputBegin "
                               + std::to_string( outputBegin ) )
                                .c_str() );
}

// Rejects partially overlapping input and output views - the scan reads the input twice (once for
// the block reductions, once for the final scan), so writes into the not-yet-read input would
// corrupt the result. Exactly matching ranges are allowed: the scan then works in-place, exactly
// like TNL's inplaceInclusiveScan and inplaceExclusiveScan (which pass the same array as the
// input and the output).
//
// The input and output have the same value type in all bound overloads, so the ranges are
// compared as pointers to the value type. The ordering uses std::less, which is a total order
// even for pointers into unrelated allocations (built-in < has unspecified results there).
// Pointer arithmetic on the value type is well-defined for the computed in-bounds indices;
// empty views have begin == end == 0, so null data pointers are only ever offset by zero.
template< typename InputViewType, typename OutputViewType, typename Index >
void
check_scan_overlap( const InputViewType& input, Index begin, Index end, const OutputViewType& output, Index outputBegin )
{
   using Value = std::remove_const_t< typename OutputViewType::ValueType >;
   const Value* const input_data = input.getData();
   const Value* const output_data = output.getData();
   const Value* const input_first = input_data + begin;
   const Value* const input_last = input_data + end;
   const Value* const output_first = output_data + outputBegin;
   const Value* const output_last = output_data + outputBegin + ( end - begin );
   const std::less< const Value* > less{};
   const bool overlaps = less( input_first, output_last ) && less( output_first, input_last );
   const bool identical = input_first == output_first && input_last == output_last;
   if( overlaps && ! identical )
      throw nb::value_error( "the input and output views overlap - use the in-place scan functions to scan an array in-place" );
}

// Returns the identity element which the scan uses for the given reduction and value type. It
// is obtained from the reduction function object, like in the corresponding TNL::Algorithms::scan
// overload, except for LogicalAnd on non-bool value types: TNL uses numeric_limits<T>::max()
// there, which is a left identity of the operation, but not idempotent under the composition
// used by the scan kernels (the logical and narrows the result back to the value type), so an
// exclusive scan would write a different first element on Host (the identity) than on CUDA
// (reduction(identity, identity), i.e. 1). The value 1 is both a left identity and idempotent,
// so it keeps the devices consistent. It also satisfies the identity check which TNL asserts
// in debug builds (TNL_ASSERT_EQ(reduction(identity, identity), identity)).
template< typename ValueType, typename Reduction >
constexpr ValueType
get_scan_identity( const Reduction& )
{
   if constexpr( std::is_same_v< Reduction, TNL::LogicalAnd > && ! std::is_same_v< ValueType, bool > ) {
      return static_cast< ValueType >( 1 );
   }
   else {
      return Reduction::template getIdentity< ValueType >();
   }
}

// Defines the "inclusiveScan" and "exclusiveScan" overloads for the given input view type, output
// view type and reduction function object. The output must be a mutable view.
template< typename InputViewType, typename OutputViewType, typename Reduction >
void
def_outofplace_scans( nb::module_& m )
{
   using IndexType = typename InputViewType::IndexType;
   using OutputValueType = typename OutputViewType::ValueType;

   m.def(
      "inclusiveScan",
      []( const InputViewType& input,
          const OutputViewType& output,
          const Reduction& reduction,
          IndexType begin,
          IndexType end,
          IndexType outputBegin )
      {
         end = check_scan_range( input.getSize(), begin, end );
         check_scan_output_range( output.getSize(), outputBegin, end - begin );
         check_scan_overlap( input, begin, end, output, outputBegin );
         // a local copy of the output view makes it mutable (TNL takes the output by a non-const reference)
         OutputViewType output_view = output;
         const OutputValueType identity = get_scan_identity< OutputValueType >( reduction );
         TNL::Algorithms::inclusiveScan( input.getConstView(), output_view, begin, end, outputBegin, reduction, identity );
      },
      nb::arg( "input" ),
      nb::arg( "output" ),
      nb::arg( "op" ),
      nb::arg( "begin" ) = 0,
      nb::arg( "end" ) = 0,
      nb::arg( "outputBegin" ) = 0 );

   m.def(
      "exclusiveScan",
      []( const InputViewType& input,
          const OutputViewType& output,
          const Reduction& reduction,
          IndexType begin,
          IndexType end,
          IndexType outputBegin )
      {
         end = check_scan_range( input.getSize(), begin, end );
         check_scan_output_range( output.getSize(), outputBegin, end - begin );
         check_scan_overlap( input, begin, end, output, outputBegin );
         // a local copy of the output view makes it mutable (TNL takes the output by a non-const reference)
         OutputViewType output_view = output;
         const OutputValueType identity = get_scan_identity< OutputValueType >( reduction );
         TNL::Algorithms::exclusiveScan( input.getConstView(), output_view, begin, end, outputBegin, reduction, identity );
      },
      nb::arg( "input" ),
      nb::arg( "output" ),
      nb::arg( "op" ),
      nb::arg( "begin" ) = 0,
      nb::arg( "end" ) = 0,
      nb::arg( "outputBegin" ) = 0 );
}

// Defines the "inplaceInclusiveScan" and "inplaceExclusiveScan" overloads for the given mutable
// view type and reduction function object.
template< typename ViewType, typename Reduction >
void
def_inplace_scans( nb::module_& m )
{
   using IndexType = typename ViewType::IndexType;
   using ValueType = typename ViewType::ValueType;

   m.def(
      "inplaceInclusiveScan",
      []( const ViewType& view, const Reduction& reduction, IndexType begin, IndexType end )
      {
         end = check_scan_range( view.getSize(), begin, end );
         // a local copy of the view makes it mutable (TNL takes the array by a non-const reference)
         ViewType array = view;
         const ValueType identity = get_scan_identity< ValueType >( reduction );
         TNL::Algorithms::inplaceInclusiveScan( array, begin, end, reduction, identity );
      },
      nb::arg( "array" ),
      nb::arg( "op" ),
      nb::arg( "begin" ) = 0,
      nb::arg( "end" ) = 0 );

   m.def(
      "inplaceExclusiveScan",
      []( const ViewType& view, const Reduction& reduction, IndexType begin, IndexType end )
      {
         end = check_scan_range( view.getSize(), begin, end );
         // a local copy of the view makes it mutable (TNL takes the array by a non-const reference)
         ViewType array = view;
         const ValueType identity = get_scan_identity< ValueType >( reduction );
         TNL::Algorithms::inplaceExclusiveScan( array, begin, end, reduction, identity );
      },
      nb::arg( "array" ),
      nb::arg( "op" ),
      nb::arg( "begin" ) = 0,
      nb::arg( "end" ) = 0 );
}

// Defines the "inclusiveScan" and "exclusiveScan" overloads supported by the given combination of
// input and output view types, according to the value type:
// - Plus and Multiplies are supported for all value types (on bool arrays the result of each step
//   is narrowed back to bool, so Plus acts as a logical OR and Multiplies as a logical AND),
// - Min, Max, LogicalAnd and LogicalOr require an arithmetic (non-complex) value type,
// - BitAnd, BitOr and BitXor require an integral value type other than bool.
template< typename InputViewType, typename OutputViewType >
void
def_scan_functions( nb::module_& m )
{
   using ValueType = std::remove_const_t< typename InputViewType::ValueType >;

   def_outofplace_scans< InputViewType, OutputViewType, TNL::Plus >( m );
   def_outofplace_scans< InputViewType, OutputViewType, TNL::Multiplies >( m );

   if constexpr( std::is_arithmetic_v< ValueType > ) {
      def_outofplace_scans< InputViewType, OutputViewType, TNL::Min >( m );
      def_outofplace_scans< InputViewType, OutputViewType, TNL::Max >( m );
      def_outofplace_scans< InputViewType, OutputViewType, TNL::LogicalAnd >( m );
      def_outofplace_scans< InputViewType, OutputViewType, TNL::LogicalOr >( m );
   }

   if constexpr( std::is_integral_v< ValueType > && ! std::is_same_v< ValueType, bool > ) {
      def_outofplace_scans< InputViewType, OutputViewType, TNL::BitAnd >( m );
      def_outofplace_scans< InputViewType, OutputViewType, TNL::BitOr >( m );
      def_outofplace_scans< InputViewType, OutputViewType, TNL::BitXor >( m );
   }
}

// Defines the "inplaceInclusiveScan" and "inplaceExclusiveScan" overloads supported by the given
// mutable view type, according to its value type (the same restrictions as in def_scan_functions).
template< typename ViewType >
void
def_inplace_scan_functions( nb::module_& m )
{
   using ValueType = std::remove_const_t< typename ViewType::ValueType >;

   def_inplace_scans< ViewType, TNL::Plus >( m );
   def_inplace_scans< ViewType, TNL::Multiplies >( m );

   if constexpr( std::is_arithmetic_v< ValueType > ) {
      def_inplace_scans< ViewType, TNL::Min >( m );
      def_inplace_scans< ViewType, TNL::Max >( m );
      def_inplace_scans< ViewType, TNL::LogicalAnd >( m );
      def_inplace_scans< ViewType, TNL::LogicalOr >( m );
   }

   if constexpr( std::is_integral_v< ValueType > && ! std::is_same_v< ValueType, bool > ) {
      def_inplace_scans< ViewType, TNL::BitAnd >( m );
      def_inplace_scans< ViewType, TNL::BitOr >( m );
      def_inplace_scans< ViewType, TNL::BitXor >( m );
   }
}
