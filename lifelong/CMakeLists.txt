cmake_minimum_required(VERSION 3.16)
project(lacam-project CXX)

add_subdirectory(./lacam)
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/argparse/CMakeLists.txt")
  find_package(Git REQUIRED)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" submodule update --init --recursive -- third_party/argparse
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    RESULT_VARIABLE ARGPARSE_UPDATE_RESULT
  )
  if(NOT ARGPARSE_UPDATE_RESULT EQUAL 0 OR
     NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/argparse/CMakeLists.txt")
    message(FATAL_ERROR "Failed to initialize third_party/argparse")
  endif()
endif()
add_subdirectory(./third_party/argparse)

add_executable(main main.cpp)
target_compile_features(main PUBLIC cxx_std_17)
target_link_libraries(main lacam argparse)

# test
enable_testing()
file(GLOB TEST_FILES "./tests/test_*.cpp")
foreach(file ${TEST_FILES})
  string(REGEX MATCH "test\_[^\.]+" name "${file}")
  add_executable(${name} ${file})
  target_link_libraries(${name} lacam)
  add_test(${name} ${name})
endforeach()
