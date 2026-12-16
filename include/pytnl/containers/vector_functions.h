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
      m.def(
         "sign",
         []( const VectorType& v )
         {
            return VectorType( TNL::sign( v ) );
         } );
   }
   if constexpr( std::is_floating_point_v< RealType > ) {
      m.def(
         "sin",
         []( const VectorType& v )
         {
            return VectorType( TNL::sin( v ) );
         } );
   }
}
