cmake_minimum_required(VERSION 3.18)

project(planner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Use an installed pybind11 package when available; otherwise fetch a pinned release.
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG QUIET)

if(NOT pybind11_FOUND)
    include(FetchContent)
    FetchContent_Declare(
        pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG v2.13.6
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(pybind11)
endif()

set(PLANNER_CORE_SOURCES
    src/motion_planner.cc
    src/node.cc
    src/planner.cc
    src/task_planner.cc
)

pybind11_add_module(planner MODULE src/main.cc ${PLANNER_CORE_SOURCES})

target_include_directories(planner PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

include(CTest)
if(BUILD_TESTING)
    add_executable(planner_smoke tests/planner_smoke.cpp ${PLANNER_CORE_SOURCES})
    target_include_directories(planner_smoke PRIVATE
        "${PROJECT_SOURCE_DIR}/include"
        "${PROJECT_SOURCE_DIR}/src"
    )
    add_test(NAME planner_smoke COMMAND planner_smoke)
endif()

# Keep the extension in build/; mainProgram.py adds this directory to sys.path.
set_target_properties(planner PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/build"
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/build"
)
foreach(config Debug Release RelWithDebInfo MinSizeRel)
    set_target_properties(planner PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY_${config} "${PROJECT_SOURCE_DIR}/build"
        RUNTIME_OUTPUT_DIRECTORY_${config} "${PROJECT_SOURCE_DIR}/build"
    )
endforeach()
