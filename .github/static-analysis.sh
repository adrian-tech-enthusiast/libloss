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
# - FAMILY_WARNING_FLAGS: The family's gcc warnings, on top of -Wall -Werror
#   -pedantic-errors.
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
FAMILY_WARNING_FLAGS='-Wextra -Werror=return-mismatch -Werror=int-conversion -Werror=implicit-function-declaration -Werror=incompatible-pointer-types -Wconversion -Wdouble-promotion -Wformat=2 -Wformat-overflow=2 -Wformat-truncation=2 -Wwrite-strings -Wcast-qual -Wmissing-prototypes -Wmissing-declarations -Wstrict-prototypes -Wold-style-definition -Wshadow -Wnull-dereference -Wcast-align=strict -Wpointer-arith -Wundef -Wvla -Walloca -Wredundant-decls -Wjump-misses-init -Wlogical-op -Wduplicated-cond -Wduplicated-branches -Winit-self -Warray-bounds=2 -Wshift-overflow=2 -Wstringop-overflow=4 -Wbad-function-cast -Wnested-externs';   # The family's gcc warnings, on top of -Wall -Werror -pedantic-errors.
ANALYZER_FLAGS='-fanalyzer';   # The static analyzer to build with.
APP_NAME="$BASE_NAME.app";

# Search paths for library and test code.
CODE_SEARCH_PATHS="$PROJECT_PATH/include $PROJECT_PATH/tests";

# Build path for this job.
BUILD_PATH="$PROJECT_PATH/build/analyzer";

# Ensure the libactivation dependency is installed locally: the derivatives in
# loss.h call its static inline functions.
if [ ! -f "$PROJECT_PATH/deps/activation.h" ]; then
  "$script_dir/install_from_remote.sh";
fi

# Clean up the build directory before the build.
rm -rf "$BUILD_PATH" && mkdir -p "$BUILD_PATH";

# Get the list of code files to compile.
header_files_to_compile=$(find $CODE_SEARCH_PATHS -maxdepth 3 -type f -name "*.h" -not -path '*/\.*' | sort);
source_files_to_compile=$(find $CODE_SEARCH_PATHS -maxdepth 3 -type f -name "*.c" -not -path '*/\.*' | sort);
files_to_compile="$header_files_to_compile $source_files_to_compile";

# Go to the build path, so the -save-temps files stay inside it.
cd "$BUILD_PATH" || exit;

# Compile the test app with the static analyzer.
gcc -march="$MARCH" -ffp-contract=off -g -fpic -save-temps -Wall -Werror -std=c11 -pedantic-errors $FAMILY_WARNING_FLAGS -I"$PROJECT_PATH/deps" $ANALYZER_FLAGS -o "$APP_NAME" $files_to_compile -lm;
if [ $? -ne 0 ]; then
  echo "Static Analysis Compile Failed!";
  exit 1;
fi
