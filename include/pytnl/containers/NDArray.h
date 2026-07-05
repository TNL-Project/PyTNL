#pragma once

#include <array>

#include <pytnl/pytnl.h>

#include <TNL/Containers/NDArray.h>
#include <TNL/Allocators/CudaHost.h>
#include <TNL/Allocators/CudaManaged.h>

#include "dlpack.h"
#include "buffer_protocol.h"
#include "cuda_typestr.h"

template< typename Index >
void
ndarray_check_index( std::size_t i, Index idx, Index size )
{
   if( idx < 0 )
      throw nb::index_error(
         ( std::to_string( i ) + "-th index is out-of-bounds: " + std::to_string( idx ) + " < 0" ).c_str() );
   if( idx >= size )
      throw nb::index_error(
         ( std::to_string( i ) + "-th index is out-of-bounds: " + std::to_string( idx ) + " >= " + std::to_string( size ) )
            .c_str() );
}

template< typename ArrayType, typename... Args >
void
ndarray_indexing( nb::class_< ArrayType, Args... >& array )
{
   using IndexType = typename ArrayType::IndexType;
   using ValueType = typename ArrayType::ValueType;
   constexpr std::size_t dim = ArrayType::getDimension();

   array.def(
      "__getitem__",
      []( ArrayType& self, nb::object indices ) -> ValueType
      {
         nb::tuple tuple_indices;

         if( nb::isinstance< nb::tuple >( indices ) ) {
            tuple_indices = nb::cast< nb::tuple >( indices );
         }
         else {
            tuple_indices = nb::make_tuple( indices );
         }

         if( tuple_indices.size() != dim ) {
            throw nb::value_error( ( "Expected " + std::to_string( dim ) + " indices" ).c_str() );
         }

         std::array< IndexType, dim > indices_array;
         for( std::size_t i = 0; i < dim; ++i ) {
            indices_array[ i ] = nb::cast< IndexType >( tuple_indices[ i ] );
            if( ArrayType::SizesHolderType::getStaticSize( i ) > 0 )
               ndarray_check_index( i, indices_array[ i ], ArrayType::SizesHolderType::getStaticSize( i ) );
            else
               ndarray_check_index( i, indices_array[ i ], self.getSizes()[ i ] );
         }

         // Unpack the array into the operator()
         return std::apply(
            [ & ]( auto... indices ) -> ValueType
            {
               // getElement is equivalent to operator[] on host but works on cuda
               return self.getElement( indices... );
            },
            indices_array );
      },
      nb::arg( "indices" ) );

   array.def(
      "__setitem__",
      []( ArrayType& self, nb::object indices, ValueType value )
      {
         if constexpr( std::is_const_v< ValueType > ) {
            throw nb::type_error( "Cannot set element of a read-only array" );
         }
         else {
            nb::tuple tuple_indices;

            if( nb::isinstance< nb::tuple >( indices ) ) {
               tuple_indices = nb::cast< nb::tuple >( indices );
            }
            else {
               tuple_indices = nb::make_tuple( indices );
            }

            if( tuple_indices.size() != dim ) {
               throw nb::value_error( ( "Expected " + std::to_string( dim ) + " indices" ).c_str() );
            }

            std::array< IndexType, dim > indices_array;
            for( std::size_t i = 0; i < dim; ++i ) {
               indices_array[ i ] = nb::cast< IndexType >( tuple_indices[ i ] );
               if( ArrayType::SizesHolderType::getStaticSize( i ) > 0 )
                  ndarray_check_index( i, indices_array[ i ], ArrayType::SizesHolderType::getStaticSize( i ) );
               else
                  ndarray_check_index( i, indices_array[ i ], self.getSizes()[ i ] );
            }

            // Unpack and assign
            std::apply(
               [ & ]( auto... indices )
               {
                  // setElement is equivalent to operator[] on host but works on cuda
                  const auto idx = self.getStorageIndex( indices... );
                  self.getStorageArrayView().setElement( idx, value );
               },
               indices_array );
         }
      },
      nb::arg( "indices" ),
      nb::arg( "value" ) );
}

template< typename ArrayType, typename... Args >
void
ndarray_iteration( nb::class_< ArrayType, Args... >& array )
{
   using SizesHolderType = typename ArrayType::SizesHolderType;

   // FIXME: calling Python functions does not work on CUDA (even using Devices::Host fails due to GIL...)
   if constexpr( ! std::is_same_v< typename ArrayType::DeviceType, TNL::Devices::GPU > ) {
      array
         .def(
            "forAll",
            []( ArrayType& self, const nb::typed< nb::callable, nb::ellipsis, nb::any >& f )
            {
               self.template forAll< TNL::Devices::Sequential >( f );
            },
            nb::arg( "f" ),
            "Evaluates the function `f` for all elements of the array. "
            "The function is called with N indices, where N is the array dimension." )
         .def(
            "forInterior",
            []( ArrayType& self, const nb::typed< nb::callable, nb::ellipsis, nb::any >& f )
            {
               self.template forInterior< TNL::Devices::Sequential >( f );
            },
            nb::arg( "f" ),
            "Evaluates the function `f` for all interior elements of the array. "
            "Excludes one element from each side of each dimension." )
         .def(
            "forInterior",
            []( ArrayType& self,
                const SizesHolderType& begins,
                const SizesHolderType& ends,
                const nb::typed< nb::callable, nb::ellipsis, nb::any >& f )
            {
               self.template forInterior< TNL::Devices::Sequential >( begins, ends, f );
            },
            nb::arg( "begins" ),
            nb::arg( "ends" ),
            nb::arg( "f" ),
            "Evaluates the function `f` for all elements inside the given N-dimensional range `[begins, ends)`." )
         .def(
            "forBoundary",
            []( ArrayType& self, const nb::typed< nb::callable, nb::ellipsis, nb::any >& f )
            {
               self.template forBoundary< TNL::Devices::Sequential >( f );
            },
            nb::arg( "f" ),
            "Evaluates the function `f` for all boundary elements of the array." )
         .def(
            "forBoundary",
            []( ArrayType& self,
                const SizesHolderType& skipBegins,
                const SizesHolderType& skipEnds,
                const nb::typed< nb::callable, nb::ellipsis, nb::any >& f )
            {
               self.template forBoundary< TNL::Devices::Sequential >( skipBegins, skipEnds, f );
            },
            nb::arg( "skipBegins" ),
            nb::arg( "skipEnds" ),
            nb::arg( "f" ),
            "Evaluates the function `f` for all elements outside the given N-dimensional range "
            "`[skipBegins, skipEnds)`." );
   }
}

template< typename IndexerType >
nb::class_< IndexerType >
export_NDArrayIndexer( nb::module_& m, const char* name )
{
   using IndexType = typename IndexerType::IndexType;
   using SizesHolderType = typename IndexerType::SizesHolderType;
   using StridesHolderType = typename IndexerType::StridesHolderType;
   using OverlapsType = typename IndexerType::OverlapsType;

   auto indexer =  //
      nb::class_< IndexerType >( m, name )
         // Typedefs
         .def_prop_ro_static(  //
            "IndexType",
            []( nb::handle ) -> nb::typed< nb::handle, nb::type_object >
            {
               // nb::type<> does not handle generic types like int, float, etc.
               // https://github.com/wjakob/nanobind/discussions/1070
               if constexpr( std::is_integral_v< IndexType > ) {
                  return nb::borrow( &PyLong_Type );
               }
               else {
                  return nb::type< IndexType >();
               }
            } )
         // No bindings for other types like SizesHolderType, StridesHolderType, and OverlapsType
         // (we have type casters instead)

         // Default constructor
         .def( nb::init<>(), "Constructs an empty NDArrayIndexer with zero sizes and strides" )

         // Constructor from sizes, strides, overlaps
         .def( nb::init< const SizesHolderType&, const StridesHolderType&, const OverlapsType& >(),
               "Constructs with given sizes, strides, and overlaps",
               nb::arg( "sizes" ),
               nb::arg( "strides" ),
               nb::arg( "overlaps" ) )

         // Dimension getter
         .def_static( "getDimension", &IndexerType::getDimension, "Returns the dimension of the N-dimensional array, i.e. N" )

         // Accessors
         .def( "getSizes",
               nb::overload_cast<>( &IndexerType::getSizes, nb::const_ ),
               "Returns the sizes of the array (as a tuple in Python)" )
         .def( "getStrides",
               nb::overload_cast<>( &IndexerType::getStrides, nb::const_ ),
               "Returns the strides of the array (as a tuple in Python)" )
         .def( "getOverlaps",
               nb::overload_cast<>( &IndexerType::getOverlaps, nb::const_ ),
               "Returns the overlaps of the array (as a tuple in Python)" )

         // Storage size
         .def( "getStorageSize", &IndexerType::getStorageSize, "Returns the total size needed to store the array" )

         // Storage index computation
         .def(
            "getStorageIndex",
            []( const IndexerType& self, const nb::args& indices )
            {
               if( len( static_cast< const nb::tuple& >( indices ) ) != IndexerType::getDimension() ) {
                  throw nb::value_error( "Incorrect number of indices" );
               }

               std::array< IndexType, IndexerType::getDimension() > indices_array;
               for( size_t i = 0; i < indices_array.size(); ++i ) {
                  indices_array[ i ] = nb::cast< IndexType >( indices[ i ] );
                  ndarray_check_index( i, indices_array[ i ], self.getSizes()[ i ] );
               }

               return std::apply(
                  [ & ]( auto... indices )
                  {
                     return self.getStorageIndex( indices... );
                  },
                  indices_array );
            },
            nb::sig( "def getStorageIndex(self, *indices: int) -> int" ),
            "Computes the linear storage index from N-dimensional indices" )

         // Contiguity check
         .def(
            "isContiguousBlock",
            []( const IndexerType& self, const SizesHolderType& begins, const SizesHolderType& ends )
            {
               return self.isContiguousBlock( begins, ends );
            },
            "Checks if a given block is contiguous",
            nb::arg( "begins" ),
            nb::arg( "ends" ) )

         // String representation
         .def(
            "__str__",
            []( const IndexerType& self )
            {
               constexpr std::size_t dim = IndexerType::getDimension();
               std::ostringstream oss;
               oss << "NDArrayIndexer[" << dim << "](";
               TNL::Algorithms::staticFor< std::size_t, 0, dim >(
                  [ & ]( auto i )
                  {
                     if constexpr( i > 0 )
                        oss << ", ";
                     oss << self.template getSize< i >();
                  } );
               oss << ")";
               return oss.str();
            },
            "Returns a readable string representation of the indexer" );

   return indexer;
}

template< typename ArrayType >
void
cuda_ndarray_launch( ArrayType& self_cpp, nb::object kernel, const char* launcher_name )
{
   nb::object self_py = nb::find( self_cpp );
   if( ! self_py )
      self_py = nb::cast( &self_cpp, nb::rv_policy::reference );
   nb::object launch = nb::module_::import_( "pytnl.cuda_kernels" ).attr( launcher_name );
   launch( self_py, kernel );
}

template< typename ArrayType >
void
export_NDArray( nb::module_& m, const char* name )
{
   using IndexerType = typename ArrayType::IndexerType;
   using ValueType = typename ArrayType::ValueType;
   using DeviceType = typename ArrayType::DeviceType;

   auto array =  //
      nb::class_< ArrayType, IndexerType >(
         m, name, nb::type_slots( pytnl::containers::buffer_protocol::ndarray_buffer_slots< ArrayType >() ) )
         // Typedefs
         .def_prop_ro_static(  //
            "IndexerType",
            []( nb::handle ) -> nb::typed< nb::handle, nb::type_object >
            {
               return nb::type< IndexerType >();
            } )
         .def_prop_ro_static(  //
            "ValueType",
            []( nb::handle ) -> nb::typed< nb::handle, nb::type_object >
            {
               // nb::type<> does not handle generic types like int, float, etc.
               // https://github.com/wjakob/nanobind/discussions/1070
               if constexpr( std::is_same_v< ValueType, bool > ) {
                  return nb::borrow( &PyBool_Type );
               }
               else if constexpr( std::is_integral_v< ValueType > ) {
                  return nb::borrow( &PyLong_Type );
               }
               else if constexpr( std::is_floating_point_v< ValueType > ) {
                  return nb::borrow( &PyFloat_Type );
               }
               else if constexpr( TNL::is_complex_v< ValueType > ) {
                  return nb::borrow( &PyComplex_Type );
               }
               else {
                  return nb::type< ValueType >();
               }
            } )
         .def_prop_ro_static(  //
            "ViewType",
            []( nb::handle ) -> nb::typed< nb::handle, nb::type_object >
            {
               return nb::type< typename ArrayType::ViewType >();
            } )
         .def_prop_ro_static(  //
            "ConstViewType",
            []( nb::handle ) -> nb::typed< nb::handle, nb::type_object >
            {
               return nb::type< typename ArrayType::ConstViewType >();
            } )

         // Constructors
         .def( nb::init<>() )
         .def( nb::init< ArrayType >(), nb::arg( "other" ) )

         // NDArrayView getters
         .def( "getView", &ArrayType::getView )
         .def( "getConstView", &ArrayType::getConstView )
         // TODO: getSubarrayView (requires template parameters...)

         // Internal storage
         .def( "getStorageArrayView",
               &ArrayType::getStorageArrayView,
               nb::rv_policy::reference_internal,
               "Return an ArrayView for the underlying storage array." )

         // Assignment
         .def( "assign",
               []( ArrayType& array, const ArrayType& other ) -> ArrayType&
               {
                  if constexpr( std::is_const_v< ValueType > )
                     throw nb::type_error( "Cannot assign into constant array" );
                  else
                     return array = other;
               } )

         // Comparison
         .def( nb::self == nb::self, nb::sig( "def __eq__(self, arg: object, /) -> bool" ) )
         .def( nb::self != nb::self, nb::sig( "def __ne__(self, arg: object, /) -> bool" ) )

         // String representation
         .def(
            "__str__",
            []( const ArrayType& self )
            {
               constexpr std::size_t dim = ArrayType::getDimension();
               std::ostringstream oss;
               oss << "NDArray[" << dim << ", ";
               if constexpr( std::is_same_v< ValueType, bool > ) {
                  oss << "bool";
               }
               else if constexpr( std::is_integral_v< ValueType > ) {
                  oss << "int";
               }
               else if constexpr( std::is_floating_point_v< ValueType > ) {
                  oss << "float";
               }
               else if constexpr( TNL::is_complex_v< ValueType > ) {
                  oss << "complex";
               }
               else {
                  oss << TNL::getType( ValueType{} );
               }
               oss << ", ";
               if constexpr( std::is_same_v< DeviceType, TNL::Devices::Cuda > )
                  oss << "Cuda";
               else
                  oss << "Host";
               oss << "](";
               TNL::Algorithms::staticFor< std::size_t, 0, dim >(
                  [ & ]( auto i )
                  {
                     if constexpr( i > 0 )
                        oss << ", ";
                     oss << self.template getSize< i >();
                  } );
               oss << ")";
               return oss.str();
            },
            "Returns a readable string representation of the array" )
      //
      ;

   // Interoperability with Python array API standard (DLPack)
   // (note that the set of dtypes supported by DLPack is limited)
   if constexpr( nb::dtype< ValueType >().bits != 0 ) {
      array
         .def(
            "__dlpack__",
            []( nb::pointer_and_handle< ArrayType > self, nb::kwargs kwargs )
            {
               int device_id = 0;
               // FIXME: DLPack support switching CUDA devices but TNL does not
               if constexpr( std::is_same_v< DeviceType, TNL::Devices::Cuda > )
                  device_id = TNL::Backend::getDevice();

               constexpr std::size_t dim = ArrayType::getDimension();
               std::array< std::size_t, dim > sizes;
               std::array< std::int64_t, dim > strides;
               TNL::Algorithms::staticFor< std::size_t, 0, dim >(
                  [ & ]( auto i )
                  {
                     sizes[ i ] = self.p->template getSize< i >();
                     strides[ i ] = self.p->template getStride< i >();
                  } );

               using array_api_t = nb::ndarray< nb::array_api, ValueType >;
               array_api_t array_api(
                  self.p->getData(),
                  dim,
                  sizes.data(),
                  self.h,  // pass the Python object associated with `self` as owner
                  strides.data(),
                  nb::dtype< ValueType >(),
                  dlpack_device< ArrayType >().first,
                  device_id );

               // call the array_api's __dlpack__ Python method to properly handle the kwargs
               nb::object aa = nb::cast( array_api, nb::rv_policy::reference_internal, self.h );
               return aa.attr( "__dlpack__" )( **kwargs );
            },
            nb::sig( "def __dlpack__(self, **kwargs: typing.Any) -> typing_extensions.CapsuleType" ) )
         .def_static( "__dlpack_device__", dlpack_device< ArrayType > );
   }

   // Interoperability via CUDA Array Interface (CAI) version 3
   // https://nvidia.github.io/numba-cuda/user/cuda_array_interface.html
   //
   // WARNING: this exposes the raw GPU device pointer as a Python integer in
   // iface["data"][0]. The returned dict does NOT keep the source array alive;
   // consumers must hold a reference to the TNL array for as long as they use
   // the pointer. The read_only flag (iface["data"][1]) is advisory only -- CAI
   // consumers such as CuPy or numba are not required to enforce it, so a
   // ConstNDArrayView can still be mutated through a writable view created
   // from the same pointer. Prefer DLPack (`__dlpack__`) for interop that
   // preserves lifetime and const semantics.
   if constexpr( std::is_same_v< DeviceType, TNL::Devices::Cuda > && nb::dtype< ValueType >().bits != 0 ) {
      array.def_prop_ro(
         "__cuda_array_interface__",
         []( ArrayType& array ) -> nb::dict
         {
            constexpr std::size_t dim = ArrayType::getDimension();

            // Build shape and byte-strides tuples dimension-by-dimension.
            nb::list shape_list;
            nb::list strides_list;
            TNL::Algorithms::staticFor< std::size_t, 0, dim >(
               [ & ]( auto i )
               {
                  shape_list.append( array.template getSize< i >() );
                  // CAI strides are in bytes; TNL getStride returns element offset.
                  strides_list.append(
                     static_cast< std::ptrdiff_t >( array.template getStride< i >() )
                     * static_cast< std::ptrdiff_t >( sizeof( std::remove_const_t< ValueType > ) ) );
               } );

            nb::dict iface;
            iface[ "shape" ] = nb::tuple( shape_list );
            // typestr: NumPy-format type string (endianness + kind + itemsize)
            iface[ "typestr" ] = cuda_typestr< ValueType >();
            // data: (device_pointer_as_int, read_only_flag)
            iface[ "data" ] = nb::make_tuple(
               reinterpret_cast< std::uintptr_t >( array.getData() ),
               std::is_const_v< ValueType >  // True for ConstNDArrayView
            );
            iface[ "version" ] = 3;
            // strides in bytes (None would only be valid for C-contiguous; NDArray may not be)
            iface[ "strides" ] = nb::tuple( strides_list );
            // stream: None — TNL does not associate a CUDA stream per array;
            // consumers may enqueue operations on any stream immediately.
            iface[ "stream" ] = nb::none();
            return iface;
         },
         "CUDA Array Interface v3 dict. WARNING: exposes a raw device pointer; "
         "the returned dict does not keep this array alive and read_only is advisory." );
   }

   ndarray_indexing( array );
   ndarray_iteration( array );

   // CUDA NDArrays lack forAll/forInterior/forBoundary in C++ (calling Python
   // callbacks from a CUDA kernel does not work). Bind these methods to Python
   // helpers that JIT-compile the callback via numba-cuda-mlir and launch the
   // resulting kernel. The compiled kernel receives captured CUDA arrays as
   // parameters (not globals) to avoid numba Global IR nodes that would keep
   // nanobind instances alive past interpreter shutdown.
   if constexpr( std::is_same_v< DeviceType, TNL::Devices::Cuda > ) {
      array
         .def(
            "forAll",
            []( ArrayType& self, nb::object kernel )
            {
               cuda_ndarray_launch( self, kernel, "launch_ndarray_for_all" );
            },
            nb::arg( "kernel" ),
            "Evaluates the function `kernel` for all elements of the array. "
            "Accepts a CompiledDeviceFunc (from @compile_device_func) or a raw @cuda.jit kernel." )
         .def(
            "forInterior",
            []( ArrayType& self, nb::object kernel )
            {
               cuda_ndarray_launch( self, kernel, "launch_ndarray_for_interior" );
            },
            nb::arg( "kernel" ),
            "Evaluates the function `kernel` for all interior elements of the array. "
            "Requires a CompiledDeviceFunc (from @compile_device_func)." )
         .def(
            "forBoundary",
            []( ArrayType& self, nb::object kernel )
            {
               cuda_ndarray_launch( self, kernel, "launch_ndarray_for_boundary" );
            },
            nb::arg( "kernel" ),
            "Evaluates the function `kernel` for all boundary elements of the array. "
            "Requires a CompiledDeviceFunc (from @compile_device_func)." );
   }

   if constexpr( TNL::IsViewType< ArrayType >::value ) {
      array  //
         .def( nb::init< const ArrayType& >() )
         // FIXME: needed for implicit conversion from NDArray, but AllocatorType is ignored
         //.def( nb::init_implicit< TNL::Containers::NDArray< ... >& >() )
         .def(
            "bind",
            []( ArrayType& self, const ArrayType& other )
            {
               self.bind( other );
            } )
         .def(
            "reset",
            &ArrayType::reset,
            "Reset the array view to the empty state. There is no deallocation, it does not affect other views." )
         //
         ;
   }
   else {
      // Additional NDArray-specific methods
      array
         // Size management
         .def(
            "setSizes",
            &ArrayType::setSize,  // Note: C++ method should be renamed
            nb::arg( "sizes" ),
            "Set sizes of the array using an instance of SizesHolder (a tuple of ints in Python)" )
         .def(
            "setSizes",
            []( ArrayType& self, const nb::args& sizes )
            {
               constexpr std::size_t dim = ArrayType::getDimension();
               using IndexType = typename ArrayType::IndexType;

               if( sizes.size() != dim ) {
                  throw nb::value_error( ( "Expected " + std::to_string( dim ) + " sizes" ).c_str() );
               }

               std::array< IndexType, dim > sizes_array;
               for( std::size_t i = 0; i < dim; ++i ) {
                  sizes_array[ i ] = nb::cast< IndexType >( sizes[ i ] );
               }

               return std::apply(
                  [ & ]( auto... sizes )
                  {
                     self.setSizes( sizes... );
                  },
                  sizes_array );
            },
            nb::arg( "sizes" ),
            nb::sig( "def setSizes(self, *sizes: int) -> None" ),
            "Set sizes of the array using a sequence of ints" )
         .def(
            "setLike",
            []( ArrayType& self, const ArrayType& other )
            {
               self.setLike( other );
            },
            nb::arg( "other" ) )
         .def(
            "reset",
            &ArrayType::reset,
            "Reset the array to the empty state. The current data will be deallocated, "
            "thus all pointers and views to the array elements will become invalid." )

         // Fill
         .def( "setValue", &ArrayType::setValue, nb::arg( "value" ) )

         // Deepcopy support https://pybind11.readthedocs.io/en/stable/advanced/classes.html#deepcopy-support
         .def(
            "__copy__",
            []( const ArrayType& self )
            {
               return ArrayType( self );
            } )
         .def(
            "__deepcopy__",
            []( const ArrayType& self, nb::typed< nb::dict, nb::str, nb::any > )
            {
               return ArrayType( self );
            },
            nb::arg( "memo" ) );
   }
}
