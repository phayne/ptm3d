cmake_minimum_required(VERSION 3.10)

# Create fileio library (header only: frame_naming.h)
add_library(fileio INTERFACE)

# Set include directories for this library
target_include_directories(fileio INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

# Link with OpenMP
if(OpenMP_CXX_FOUND)
    target_link_libraries(fileio INTERFACE OpenMP::OpenMP_CXX)
    message(STATUS "fileio: Linking with OpenMP")
else()
    message(WARNING "fileio: OpenMP not found, building without parallel support")
endif()

# Export for use in other targets
set(FILEIO_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR} PARENT_SCOPE)

message(STATUS "Configured fileio library (header only)")
