cmake_minimum_required(VERSION 3.20)

project(cpp_phys_prak LANGUAGES CXX)

add_executable(practikum
    src/main.cpp
    src/solver.cpp
    src/plots.cpp
)

target_compile_features(practikum PRIVATE cxx_std_20)

if (MSVC)
    set_property(TARGET practikum PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreadedDLL"
    )
    target_compile_definitions(practikum PRIVATE
        _ITERATOR_DEBUG_LEVEL=0
    )
endif()

target_include_directories(practikum PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/lib/eigen
)

add_library(matplot STATIC IMPORTED GLOBAL)
set_target_properties(matplot PROPERTIES
    IMPORTED_LOCATION ${CMAKE_CURRENT_SOURCE_DIR}/lib/matplot.lib
)

target_link_libraries(practikum PRIVATE
    matplot
)
