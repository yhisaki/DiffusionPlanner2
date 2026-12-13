# Minimal Lanelet2 core and IO, built without ROS or mrt_cmake_modules.
# Used by the uv build only when no Lanelet2 install (for example a sourced ROS environment)
# is found. See README.md in this directory for the upstream version.
# The parent build provides Eigen3::Eigen and pugixml::pugixml, from an install or a source
# build, and adapter_provide_package.
# Boost.Serialization is only needed for the binary `.bin` map format. Without it the IO
# library reads and writes OSM only; BinHandler.cpp registers the `.bin` handler itself, so
# leaving it out needs no other change.
find_package(Boost QUIET COMPONENTS serialization)
if(TARGET Boost::serialization)
  set(LANELET2_BUNDLED_WITH_BIN ON)
else()
  set(LANELET2_BUNDLED_WITH_BIN OFF)
endif()
set(LANELET2_BUNDLED_WITH_BIN ${LANELET2_BUNDLED_WITH_BIN} PARENT_SCOPE)

file(GLOB lanelet2_core_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_core/src/*.cpp")
add_library(lanelet2_core SHARED ${lanelet2_core_sources})
target_include_directories(lanelet2_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_core/include>)
target_compile_features(lanelet2_core PUBLIC cxx_std_17)
target_link_libraries(lanelet2_core PUBLIC Boost::boost Eigen3::Eigen)

file(GLOB lanelet2_io_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_io/src/*.cpp")
if(NOT LANELET2_BUNDLED_WITH_BIN)
  list(REMOVE_ITEM lanelet2_io_sources "${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_io/src/BinHandler.cpp")
endif()
add_library(lanelet2_io SHARED ${lanelet2_io_sources})
target_include_directories(lanelet2_io PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_io/include>)
target_link_libraries(lanelet2_io PUBLIC lanelet2_core PRIVATE pugixml::pugixml)
if(LANELET2_BUNDLED_WITH_BIN)
  target_link_libraries(lanelet2_io PUBLIC Boost::serialization)
endif()

foreach(lib IN ITEMS lanelet2_core lanelet2_io)
  # The libraries are bundled next to the extension, which loads them through $ORIGIN.
  set_target_properties(${lib} PROPERTIES POSITION_INDEPENDENT_CODE ON INSTALL_RPATH "$ORIGIN")
  add_library(${lib}::${lib} ALIAS ${lib})
  # Satisfy find_package(<lib>) in T4Scene with the targets defined here.
  adapter_provide_package(${lib} 1.2.3)
endforeach()

# T4Scene and the adapter export targets that link these libraries, so they must be in an
# export set. Only the python component (shared libraries) goes into the wheel.
install(TARGETS lanelet2_core lanelet2_io EXPORT lanelet2_bundled_targets
  LIBRARY DESTINATION "${LANELET2_BUNDLED_LIBRARY_DESTINATION}" COMPONENT python)
install(EXPORT lanelet2_bundled_targets DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/lanelet2_bundled")
