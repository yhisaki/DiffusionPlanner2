# Minimal Lanelet2 core and IO, built without ROS or mrt_cmake_modules.
# Used by the uv build only when no Lanelet2 install (for example a sourced ROS environment)
# is found. See README.md in this directory for the upstream version.
find_package(Boost REQUIRED COMPONENTS filesystem serialization)
find_package(Eigen3 REQUIRED)
find_package(PkgConfig QUIET)
find_package(pugixml CONFIG QUIET)
if(NOT TARGET pugixml::pugixml AND NOT TARGET pugixml)
  # Ubuntu's libpugixml-dev ships a CMake config; fall back to pkg-config otherwise.
  pkg_check_modules(PUGIXML REQUIRED IMPORTED_TARGET pugixml)
  add_library(pugixml::pugixml ALIAS PkgConfig::PUGIXML)
elseif(NOT TARGET pugixml::pugixml)
  add_library(pugixml::pugixml ALIAS pugixml)
endif()

file(GLOB lanelet2_core_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_core/src/*.cpp")
add_library(lanelet2_core SHARED ${lanelet2_core_sources})
target_include_directories(lanelet2_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_core/include>)
target_compile_features(lanelet2_core PUBLIC cxx_std_17)
target_link_libraries(lanelet2_core PUBLIC Boost::boost Eigen3::Eigen)

file(GLOB lanelet2_io_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_io/src/*.cpp")
add_library(lanelet2_io SHARED ${lanelet2_io_sources})
target_include_directories(lanelet2_io PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_io/include>)
target_link_libraries(lanelet2_io
  PUBLIC lanelet2_core Boost::filesystem Boost::serialization
  PRIVATE pugixml::pugixml)

foreach(lib IN ITEMS lanelet2_core lanelet2_io)
  # The libraries are bundled next to the extension, which loads them through $ORIGIN.
  set_target_properties(${lib} PROPERTIES POSITION_INDEPENDENT_CODE ON INSTALL_RPATH "$ORIGIN")
  add_library(${lib}::${lib} ALIAS ${lib})
  # Satisfy find_package(<lib>) in T4Scene and the adapter with the targets defined here.
  set(stub_dir "${CMAKE_CURRENT_BINARY_DIR}/cmake/${lib}")
  file(WRITE "${stub_dir}/${lib}Config.cmake"
    "# Bundled Lanelet2: the target is defined by the parent project.\n")
  set(${lib}_DIR "${stub_dir}" CACHE PATH "Bundled ${lib}" FORCE)
endforeach()

# T4Scene and the adapter export targets that link these libraries, so they must be in an
# export set. Only the python component (shared libraries) goes into the wheel.
install(TARGETS lanelet2_core lanelet2_io EXPORT lanelet2_bundled_targets
  LIBRARY DESTINATION "${LANELET2_BUNDLED_LIBRARY_DESTINATION}" COMPONENT python)
install(EXPORT lanelet2_bundled_targets DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/lanelet2_bundled")
