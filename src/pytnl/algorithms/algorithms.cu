#include <pytnl/exceptions.h>
#include <pytnl/pytnl.h>

#include <TNL/Algorithms/reduce.h>
#include <TNL/Algorithms/scan.h>
#include <TNL/Algorithms/sort.h>
#include <TNL/Arithmetics/Complex.h>
#include <TNL/Functional.h>

#include <pytnl/algorithms/reduce_functions.h>
#include <pytnl/algorithms/scan_functions.h>
#include <pytnl/algorithms/sort_functions.h>
#include <pytnl/complex_caster.h>

using namespace TNL::Containers;

template< typename T >
using _array_view = ArrayView< T, TNL::Devices::Cuda, IndexType >;

// Python module definition
NB_MODULE( _algorithms_cuda, m )
{
   register_exceptions( m );

   // import depending modules
   nb::module_::import_( "pytnl._containers_cuda" );
   // Import the Host module so the reduction function object types (registered in its
   // "functionals" submodule) are available for the function overloads below.
   nb::module_::import_( "pytnl._algorithms" );

   // On CUDA, std::complex does not work - use TNL::Arithmetics::Complex.
   using CudaComplex = TNL::Arithmetics::Complex< RealType >;

   def_reduce_functions< _array_view< bool > >( m );
   def_reduce_functions< _array_view< bool const > >( m );
   def_reduce_functions< _array_view< IndexType > >( m );
   def_reduce_functions< _array_view< IndexType const > >( m );
   def_reduce_functions< _array_view< RealType > >( m );
   def_reduce_functions< _array_view< RealType const > >( m );
   def_reduce_functions< _array_view< CudaComplex > >( m );
   def_reduce_functions< _array_view< CudaComplex const > >( m );

   // out-of-place scans: mutable input, mutable output
   def_scan_functions< _array_view< bool >, _array_view< bool > >( m );
   def_scan_functions< _array_view< IndexType >, _array_view< IndexType > >( m );
   def_scan_functions< _array_view< RealType >, _array_view< RealType > >( m );
   def_scan_functions< _array_view< CudaComplex >, _array_view< CudaComplex > >( m );
   // out-of-place scans: const input (funnels into the same kernels as the mutable input)
   def_scan_functions< _array_view< bool const >, _array_view< bool > >( m );
   def_scan_functions< _array_view< IndexType const >, _array_view< IndexType > >( m );
   def_scan_functions< _array_view< RealType const >, _array_view< RealType > >( m );
   def_scan_functions< _array_view< CudaComplex const >, _array_view< CudaComplex > >( m );
   // in-place scans: mutable views only
   def_inplace_scan_functions< _array_view< bool > >( m );
   def_inplace_scan_functions< _array_view< IndexType > >( m );
   def_inplace_scan_functions< _array_view< RealType > >( m );
   def_inplace_scan_functions< _array_view< CudaComplex > >( m );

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
