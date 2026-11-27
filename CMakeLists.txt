cmake_minimum_required(VERSION 3.22)
project(cardsense VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(CARDSENSE_BUILD_TESTS "Compiler les tests" ON)
option(CARDSENSE_SANITIZE "Compiler avec AddressSanitizer et UBSan" OFF)
option(CARDSENSE_WARNINGS_AS_ERRORS "Avertissements traités comme des erreurs" OFF)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs freetype ml objdetect)
find_package(PkgConfig REQUIRED)
pkg_check_modules(TESSERACT REQUIRED IMPORTED_TARGET tesseract lept)
find_package(nlohmann_json 3 REQUIRED)
find_package(Threads REQUIRED)
pkg_check_modules(HTTPLIB IMPORTED_TARGET cpp-httplib)

add_library(cardsense_warnings INTERFACE)
target_compile_options(cardsense_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
if(CARDSENSE_WARNINGS_AS_ERRORS)
  target_compile_options(cardsense_warnings INTERFACE -Werror)
endif()
if(CARDSENSE_SANITIZE)
  target_compile_options(cardsense_warnings INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(cardsense_warnings INTERFACE -fsanitize=address,undefined)
endif()

# Lecture MRZ : C++ pur, sans dépendance.
add_library(cardsense_mrz src/mrz.cpp src/country_codes.cpp)
target_include_directories(cardsense_mrz PUBLIC include)
target_link_libraries(cardsense_mrz PRIVATE cardsense_warnings)

# Traitement d'image et OCR.
add_library(cardsense_vision
  src/geometry.cpp
  src/detector.cpp
  src/quality.cpp
  src/mrz_locator.cpp
  src/ocr.cpp
  src/glyphs.cpp
  src/visual_zone.cpp
  src/batch.cpp
  src/pipeline.cpp
  src/report.cpp
  src/synth.cpp)
target_include_directories(cardsense_vision PUBLIC include)
target_link_libraries(cardsense_vision
  PUBLIC cardsense_mrz ${OpenCV_LIBS} nlohmann_json::nlohmann_json Threads::Threads
  PRIVATE PkgConfig::TESSERACT cardsense_warnings)

foreach(app cardsense cardsense_synth cardsense_bench)
  add_executable(${app} apps/${app}.cpp)
  target_link_libraries(${app} PRIVATE cardsense_vision cardsense_warnings)
endforeach()

# Service REST (facultatif : nécessite cpp-httplib, paquet libcpp-httplib-dev).
if(HTTPLIB_FOUND)
  add_executable(cardsense_serveur apps/cardsense_serveur.cpp)
  target_link_libraries(cardsense_serveur PRIVATE cardsense_vision PkgConfig::HTTPLIB cardsense_warnings)
  target_compile_definitions(cardsense_serveur PRIVATE CARDSENSE_WEB_DIR="${CMAKE_SOURCE_DIR}/web")
else()
  message(STATUS "cpp-httplib introuvable : cardsense_serveur ne sera pas compilé")
endif()

if(CARDSENSE_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  add_executable(cardsense_tests tests/test_mrz.cpp tests/test_geometry.cpp tests/test_pipeline.cpp
    tests/test_glyphs.cpp tests/test_visual_zone.cpp tests/test_batch.cpp)
  target_link_libraries(cardsense_tests PRIVATE cardsense_vision GTest::gtest_main cardsense_warnings)
  target_compile_definitions(cardsense_tests PRIVATE CARDSENSE_FONT="${CMAKE_SOURCE_DIR}/assets")
  include(GoogleTest)
  gtest_discover_tests(cardsense_tests DISCOVERY_TIMEOUT 60)
endif()
