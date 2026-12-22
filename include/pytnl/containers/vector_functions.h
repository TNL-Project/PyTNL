#pragma once

#include <pytnl/pytnl.h>
#include <TNL/Containers/Vector.h>
#include <TNL/TypeTraits.h>

template< typename VectorType >
void
def_vector_functions( nb::module_& m )
{
   using RealType = typename VectorType::RealType;

   if constexpr( TNL::IsScalarType< RealType >::value && ! TNL::is_complex_v< RealType > ) {
      // Horizontal element-wise operations
      m.def(
         "minimum",
         []( const VectorType& a, const VectorType& b )
         {
            return VectorType( TNL::minimum( a, b ) );
         } );
      m.def(
         "minimum",
         []( const VectorType& a, RealType scalar )
         {
            return VectorType( TNL::minimum( a, scalar ) );
         } );
      m.def(
         "minimum",
         []( RealType scalar, const VectorType& b )
         {
            return VectorType( TNL::minimum( scalar, b ) );
         } );
      m.def(
         "maximum",
         []( const VectorType& a, const VectorType& b )
         {
            return VectorType( TNL::maximum( a, b ) );
         } );
      m.def(
         "maximum",
         []( const VectorType& a, RealType scalar )
         {
            return VectorType( TNL::maximum( a, scalar ) );
         } );
      m.def(
         "maximum",
         []( RealType scalar, const VectorType& b )
         {
            return VectorType( TNL::maximum( scalar, b ) );
         } );
      m.def(
         "sign",
         []( const VectorType& v )
         {
            return VectorType( TNL::sign( v ) );
         } );

      // Vertical reduction operations
      m.def(
         "min",
         []( const VectorType& v )
         {
            return TNL::min( v );
         } );
      m.def(
         "max",
         []( const VectorType& v )
         {
            return TNL::max( v );
         } );
      m.def(
         "argMin",
         []( const VectorType& v )
         {
            return TNL::argMin( v );
         } );
      m.def(
         "argMax",
         []( const VectorType& v )
         {
            return TNL::argMax( v );
         } );
      m.def(
         "all",
         []( const VectorType& v )
         {
            return TNL::all( v );
         } );
      m.def(
         "any",
         []( const VectorType& v )
         {
            return TNL::any( v );
         } );
      // NOTE: TNL::argAny cannot be instantiated directly on numeric vectors, because its
      //       AnyWithArg functor requires bool&. Casting the vector to bool gives first-nonzero
      //       semantics and returns std::pair< bool, IndexType >.
      m.def(
         "argAny",
         []( const VectorType& v )
         {
            return TNL::argAny( TNL::cast< bool >( v ) );
         } );
   }

   if constexpr( std::is_floating_point_v< RealType > ) {
      // Horizontal element-wise operations
      m.def(
         "sin",
         []( const VectorType& v )
         {
            return VectorType( TNL::sin( v ) );
         } );
      m.def(
         "cos",
         []( const VectorType& v )
         {
            return VectorType( TNL::cos( v ) );
         } );
      m.def(
         "tan",
         []( const VectorType& v )
         {
            return VectorType( TNL::tan( v ) );
         } );
      m.def(
         "asin",
         []( const VectorType& v )
         {
            return VectorType( TNL::asin( v ) );
         } );
      m.def(
         "acos",
         []( const VectorType& v )
         {
            return VectorType( TNL::acos( v ) );
         } );
      m.def(
         "atan",
         []( const VectorType& v )
         {
            return VectorType( TNL::atan( v ) );
         } );
      m.def(
         "sinh",
         []( const VectorType& v )
         {
            return VectorType( TNL::sinh( v ) );
         } );
      m.def(
         "cosh",
         []( const VectorType& v )
         {
            return VectorType( TNL::cosh( v ) );
         } );
      m.def(
         "tanh",
         []( const VectorType& v )
         {
            return VectorType( TNL::tanh( v ) );
         } );
      m.def(
         "asinh",
         []( const VectorType& v )
         {
            return VectorType( TNL::asinh( v ) );
         } );
      m.def(
         "acosh",
         []( const VectorType& v )
         {
            return VectorType( TNL::acosh( v ) );
         } );
      m.def(
         "atanh",
         []( const VectorType& v )
         {
            return VectorType( TNL::atanh( v ) );
         } );
      m.def(
         "exp",
         []( const VectorType& v )
         {
            return VectorType( TNL::exp( v ) );
         } );
      m.def(
         "log",
         []( const VectorType& v )
         {
            return VectorType( TNL::log( v ) );
         } );
      m.def(
         "log10",
         []( const VectorType& v )
         {
            return VectorType( TNL::log10( v ) );
         } );
      m.def(
         "log2",
         []( const VectorType& v )
         {
            return VectorType( TNL::log2( v ) );
         } );
      m.def(
         "sqrt",
         []( const VectorType& v )
         {
            return VectorType( TNL::sqrt( v ) );
         } );
      m.def(
         "cbrt",
         []( const VectorType& v )
         {
            return VectorType( TNL::cbrt( v ) );
         } );
      m.def(
         "pow",
         []( const VectorType& v, RealType exponent )
         {
            return VectorType( TNL::pow( v, exponent ) );
         } );
   }

   if constexpr( TNL::IsScalarType< RealType >::value ) {
      // Vertical reduction operations
      m.def(
         "sum",
         []( const VectorType& v )
         {
            return TNL::sum( v );
         } );
      m.def(
         "product",
         []( const VectorType& v )
         {
            return TNL::product( v );
         } );
      m.def(
         "dot",
         []( const VectorType& a, const VectorType& b )
         {
            // NOTE: for complex value types, TNL::dot computes the Hermitian product sum(conj(a)*b)
            return TNL::dot( a, b );
         } );
      m.def(
         "maxNorm",
         []( const VectorType& v )
         {
            return TNL::maxNorm( v );
         } );
      m.def(
         "l1Norm",
         []( const VectorType& v )
         {
            return TNL::l1Norm( v );
         } );
      m.def(
         "l2Norm",
         []( const VectorType& v )
         {
            return TNL::l2Norm( v );
         } );
      // NOTE: p is double, not RealType, because RealType is complex for Vector_complex
      m.def(
         "lpNorm",
         []( const VectorType& v, double p )
         {
            return TNL::lpNorm( v, p );
         } );
   }
}
