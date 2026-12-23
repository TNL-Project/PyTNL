#include <pytnl/exceptions.h>
#include <pytnl/pytnl.h>

#include <TNL/Algorithms/reduce.h>
#include <TNL/Algorithms/scan.h>
#include <TNL/Algorithms/sort.h>
#include <TNL/Functional.h>

#include <pytnl/algorithms/reduce_functions.h>
#include <pytnl/algorithms/scan_functions.h>
#include <pytnl/algorithms/sort_functions.h>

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

   // Comparison function objects used as comparators by the sorting functions. Only Less and
   // Greater are registered - they induce a strict weak ordering, which the sorting algorithms
   // require (LessEqual and GreaterEqual do not).
   nb::class_< TNL::Less >( submodule, "Less", "Function object implementing x < y." ).def( nb::init<>() );
   nb::class_< TNL::Greater >( submodule, "Greater", "Function object implementing x > y." ).def( nb::init<>() );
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

   // out-of-place scans: mutable input, mutable output
   def_scan_functions< _array_view< bool >, _array_view< bool > >( m );
   def_scan_functions< _array_view< IndexType >, _array_view< IndexType > >( m );
   def_scan_functions< _array_view< RealType >, _array_view< RealType > >( m );
   def_scan_functions< _array_view< ComplexType >, _array_view< ComplexType > >( m );
   // out-of-place scans: const input (funnels into the same kernels as the mutable input)
   def_scan_functions< _array_view< bool const >, _array_view< bool > >( m );
   def_scan_functions< _array_view< IndexType const >, _array_view< IndexType > >( m );
   def_scan_functions< _array_view< RealType const >, _array_view< RealType > >( m );
   def_scan_functions< _array_view< ComplexType const >, _array_view< ComplexType > >( m );
   // in-place scans: mutable views only
   def_inplace_scan_functions< _array_view< bool > >( m );
   def_inplace_scan_functions< _array_view< IndexType > >( m );
   def_inplace_scan_functions< _array_view< RealType > >( m );
   def_inplace_scan_functions< _array_view< ComplexType > >( m );

   // sorting: mutable views only (sorting requires an ordering, so complex arrays are not supported)
   def_sort_functions< _array_view< bool > >( m );
   def_sort_functions< _array_view< IndexType > >( m );
   def_sort_functions< _array_view< RealType > >( m );

   // sortedness checks: mutable and const views (funnels into the same kernels as the mutable views)
   def_is_sorted_functions< _array_view< bool > >( m );
   def_is_sorted_functions< _array_view< bool const > >( m );
   def_is_sorted_functions< _array_view< IndexType > >( m );
   def_is_sorted_functions< _array_view< IndexType const > >( m );
   def_is_sorted_functions< _array_view< RealType > >( m );
   def_is_sorted_functions< _array_view< RealType const > >( m );
}
