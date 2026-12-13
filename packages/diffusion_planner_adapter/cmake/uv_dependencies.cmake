# Dependencies of the uv (scikit-build) build. Each one is taken from an install when CMake
# finds it, for example from the system or a sourced ROS environment, and is otherwise built
# from a pinned source. Only a compiler, CMake, Git, Python headers, Boost headers, Protobuf
# and OpenSSL must be installed.
include(FetchContent)
# Reuse sources already fetched into the build directory instead of updating them.
set(FETCHCONTENT_UPDATES_DISCONNECTED ON)
# Fetched static libraries are linked into the shared libraries of the wheel.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Fetched projects such as tl-expected and pugixml include CTest, which would otherwise
# create BUILD_TESTING with ON and enable the adapter's tests, which need GTest.
set(BUILD_TESTING OFF CACHE BOOL "Build the Diffusion Planner adapter tests")

set(adapter_provided_dir "${CMAKE_BINARY_DIR}/provided")

# find_package(<name>) that ignores the configs written by adapter_provide_package in a
# previous configure run, so a dependency that was built from source is built again.
macro(adapter_find_package name)
  string(FIND "${${name}_DIR}" "${adapter_provided_dir}/" adapter_provided_pos)
  if(adapter_provided_pos EQUAL 0)
    unset(${name}_DIR CACHE)
  endif()
  find_package(${name} ${ARGN} QUIET)
endmacro()

# Make later find_package(<name>) calls, including those in fetched projects such as
# T4Scene, resolve to targets that this build defines.
function(adapter_provide_package name version)
  set(dir "${adapter_provided_dir}/${name}")
  file(WRITE "${dir}/${name}Config.cmake"
    "# The targets are defined by the diffusion_planner_adapter build.\n")
  file(WRITE "${dir}/${name}ConfigVersion.cmake"
    "set(PACKAGE_VERSION ${version})\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\n")
  set(${name}_DIR "${dir}" CACHE PATH "Provided by the diffusion_planner_adapter build" FORCE)
endfunction()

set(adapter_fetched "")

adapter_find_package(tl-expected CONFIG)
if(NOT tl-expected_FOUND)
  set(EXPECTED_BUILD_TESTS OFF CACHE BOOL "")
  set(EXPECTED_BUILD_PACKAGE OFF CACHE BOOL "")
  FetchContent_Declare(tl-expected
    GIT_REPOSITORY https://github.com/TartanLlama/expected.git
    GIT_TAG v1.1.0
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(tl-expected)
  list(APPEND adapter_fetched tl-expected)
endif()

adapter_find_package(Eigen3)
if(NOT TARGET Eigen3::Eigen)
  # Only the headers are needed; Eigen's own CMake project configures tests and BLAS.
  FetchContent_Declare(eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR no-cmake-project)
  FetchContent_MakeAvailable(eigen)
  add_library(adapter_eigen INTERFACE)
  target_include_directories(adapter_eigen SYSTEM INTERFACE $<BUILD_INTERFACE:${eigen_SOURCE_DIR}>)
  add_library(Eigen3::Eigen ALIAS adapter_eigen)
  install(TARGETS adapter_eigen EXPORT adapter_fetched_targets)
  adapter_provide_package(Eigen3 3.4.0)
  list(APPEND adapter_fetched Eigen3)
endif()

# Load xtensor before the Lanelet2 package adds its legacy CMake find modules.
adapter_find_package(xtensor)
if(NOT xtensor_FOUND)
  adapter_find_package(xtl)
  if(NOT xtl_FOUND)
    FetchContent_Declare(xtl
      GIT_REPOSITORY https://github.com/xtensor-stack/xtl.git
      GIT_TAG 0.7.2
      GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(xtl)
    list(APPEND adapter_fetched xtl)
  endif()
  FetchContent_Declare(xtensor
    GIT_REPOSITORY https://github.com/xtensor-stack/xtensor.git
    GIT_TAG 0.23.10
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(xtensor)
  list(APPEND adapter_fetched xtensor)
endif()

# Use an installed Lanelet2 when found, and otherwise build the bundled core and IO libraries
# and the Autoware regulatory element types, and ship them next to the extension.
# lanelet2_io finds lanelet2_core, so both come from the same install.
adapter_find_package(lanelet2_io)
set(adapter_bundled_lanelet2 OFF)
set(LANELET2_BUNDLED_WITH_BIN OFF)
if(lanelet2_io_FOUND)
  find_package(lanelet2_core REQUIRED)
else()
  adapter_find_package(pugixml CONFIG)
  if(NOT pugixml_FOUND)
    FetchContent_Declare(pugixml
      GIT_REPOSITORY https://github.com/zeux/pugixml.git
      GIT_TAG v1.14
      GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(pugixml)
    list(APPEND adapter_fetched pugixml)
  endif()
  set(LANELET2_BUNDLED_LIBRARY_DESTINATION "${PROJECT_NAME}")
  add_subdirectory(third_party/lanelet2)
  add_subdirectory(third_party/autoware_lanelet2_extension)
  set(adapter_bundled_lanelet2 ON)
endif()

adapter_find_package(t4scene 1.0 CONFIG)
set(adapter_fetched_t4scene OFF)
if(NOT t4scene_FOUND)
  # Fetched SDK libraries are bundled next to the extension.
  set(T4SCENE_WITH_MAPS ON)
  FetchContent_Declare(t4scene
    GIT_REPOSITORY https://github.com/tier4/T4Scene.git
    GIT_TAG v1.0.0
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR t4scene)
  FetchContent_MakeAvailable(t4scene)
  set(adapter_fetched_t4scene ON)
  list(APPEND adapter_fetched t4scene)
endif()

# Headers from uv's temporary build environment would leave dangling include paths in
# compile_commands.json, so pybind11 is not a Python build requirement.
adapter_find_package(pybind11 2.12 CONFIG)
if(NOT pybind11_FOUND)
  FetchContent_Declare(pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v3.0.1
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(pybind11)
  list(APPEND adapter_fetched pybind11)
endif()

if(TARGET adapter_eigen)
  install(EXPORT adapter_fetched_targets DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/adapter_fetched")
endif()
message(STATUS "Built from source: ${adapter_fetched}; bundled Lanelet2: ${adapter_bundled_lanelet2}")
if(adapter_bundled_lanelet2 AND NOT LANELET2_BUNDLED_WITH_BIN)
  message(STATUS "Boost.Serialization not found: the bundled Lanelet2 reads and writes OSM "
    "maps only, without the binary .bin format (T4Scene LANELET2_BIN)")
endif()
