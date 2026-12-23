#include <pytnl/exceptions.h>
#include <pytnl/pytnl.h>

#include <TNL/Algorithms/reduce.h>
#include <TNL/Functional.h>

#include <pytnl/algorithms/reduce_functions.h>

using namespace TNL::Containers;

template< typename T >
using _array_view = ArrayView< T, TNL::Devices::Host, IndexType >;

void
export_functionals( nb::module_& m )
{
   auto submodule = m.def_submodule( "functionals" );

   // NOTE: The reduction function objects from TNL/Functional.h are registered as nanobind
   // classes and passed to the reduction kernels directly. They are device-independent, so
   // they are exported only from this (Host) module - the CUDA module imports this module and
   // reuses the same types in its function overloads.
   nb::class_< TNL::Plus >( submodule, "Plus", "Function object implementing x + y." ).def( nb::init<>() );
   nb::class_< TNL::Multiplies >( submodule, "Multiplies", "Function object implementing x * y." ).def( nb::init<>() );
   nb::class_< TNL::Min >( submodule, "Min", "Function object implementing min(x, y)." ).def( nb::init<>() );
   nb::class_< TNL::Max >( submodule, "Max", "Function object implementing max(x, y)." ).def( nb::init<>() );
   nb::class_< TNL::LogicalAnd >( submodule, "LogicalAnd", "Function object implementing x and y." ).def( nb::init<>() );
   nb::class_< TNL::LogicalOr >( submodule, "LogicalOr", "Function object implementing x or y." ).def( nb::init<>() );
   nb::class_< TNL::BitAnd >( submodule, "BitAnd", "Function object implementing x & y." ).def( nb::init<>() );
   nb::class_< TNL::BitOr >( submodule, "BitOr", "Function object implementing x | y." ).def( nb::init<>() );
   nb::class_< TNL::BitXor >( submodule, "BitXor", "Function object implementing x ^ y." ).def( nb::init<>() );
   nb::class_< TNL::MinWithArg >( submodule, "MinWithArg", "Function object returning the minimum value and its index." )
      .def( nb::init<>() );
   nb::class_< TNL::MaxWithArg >( submodule, "MaxWithArg", "Function object returning the maximum value and its index." )
      .def( nb::init<>() );
   nb::class_< TNL::AnyWithArg >( submodule, "AnyWithArg", "Function object returning the first nonzero value and its index." )
      .def( nb::init<>() );
}

// Python module definition
NB_MODULE( _algorithms, m )
{
   register_exceptions( m );

   // import depending modules
   nb::module_::import_( "pytnl._containers" );

   export_functionals( m );

   def_reduce_functions< _array_view< bool > >( m );
   def_reduce_functions< _array_view< bool const > >( m );
   def_reduce_functions< _array_view< IndexType > >( m );
   def_reduce_functions< _array_view< IndexType const > >( m );
   def_reduce_functions< _array_view< RealType > >( m );
   def_reduce_functions< _array_view< RealType const > >( m );
   def_reduce_functions< _array_view< ComplexType > >( m );
   def_reduce_functions< _array_view< ComplexType const > >( m );
}
