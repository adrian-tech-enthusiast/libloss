#!/bin/bash
#
# @file static-analysis.sh
# @brief Script to build the project with gcc's static analyzer.
#
# This script compiles the test app with gcc's static analyzer, -fanalyzer.
# The build flags already carry -Werror, so every analyzer report turns into a
# build error and the script fails while any report stands: the library ships
# with the analyzer reporting nothing.
#
# @usage
# Run this script from the root of your project:
#   .github/static-analysis.sh;
#
# Global settings:
# - BASE_NAME: Base name for the project.
# - PROJECT_PATH: Root path of the project.
# - MARCH: The gcc -march target.
# - ANALYZER_FLAGS: The static analyzer to build with.
# - CODE_SEARCH_PATHS: Search paths for the library and test code.
# - BUILD_PATH: Build directory for this job.

# Determine the directory of the script.
script_path=$(readlink -f "$0");
script_dir=$(dirname "$script_path");

# Root path of the project.
PROJECT_PATH=$(dirname "$script_dir");

# Global settings.
BASE_NAME='libloss';   # Base name for the project.
MARCH=${MARCH:-x86-64-v2};   # The gcc -march target; portable, so the run does not depend on the machine's CPU.
ANALYZER_FLAGS='-fanalyzer';   # The static analyzer to build with.
APP_NAME="$BASE_NAME.app";

# Search paths for library and test code.
CODE_SEARCH_PATHS="$PROJECT_PATH/include $PROJECT_PATH/tests";

# Build path for this job.
BUILD_PATH="$PROJECT_PATH/build/analyzer";

# Clean up the build directory before the build.
rm -rf "$BUILD_PATH" && mkdir -p "$BUILD_PATH";

# Get the list of code files to compile.
header_files_to_compile=$(find $CODE_SEARCH_PATHS -maxdepth 3 -type f -name "*.h" -not -path '*/\.*' | sort);
source_files_to_compile=$(find $CODE_SEARCH_PATHS -maxdepth 3 -type f -name "*.c" -not -path '*/\.*' | sort);
files_to_compile="$header_files_to_compile $source_files_to_compile";

# Go to the build path, so the -save-temps files stay inside it.
cd "$BUILD_PATH" || exit;

# Compile the test app with the static analyzer.
gcc -march="$MARCH" -g -fpic -save-temps -Wall -Werror -pedantic-errors $ANALYZER_FLAGS -o "$APP_NAME" $files_to_compile -lm;
if [ $? -ne 0 ]; then
  echo "Static Analysis Compile Failed!";
  exit 1;
fi
