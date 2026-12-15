#!/bin/bash
#
# @file test-build.sh
# @brief Test that the build script passes only the source files to gcc.
#
# The build script must pass the .c files to gcc and no .h files: the
# headers are compiled through the sources that include them, so passing
# them builds nothing the library uses. The test copies the code into a
# scratch directory, puts a stub compiler first on the path, and runs the
# build script there. The stub records every argument it receives. The
# test fails if gcc receives a header file, or if it does not receive
# every source file.
#
# @usage
# Run this script from the root of your project:
#   .github/test-build.sh;
#
# Global settings:
# - PROJECT_PATH: Root path of the project.
# - BUILD_SCRIPT: The build script under test.

# Determine the directory of the script.
script_path=$(readlink -f "$0");
script_dir=$(dirname "$script_path");

# Root path of the project.
PROJECT_PATH=$(dirname "$script_dir");

# Global settings.
BUILD_SCRIPT="$PROJECT_PATH/.github/build.sh";   # The build script under test.

# Create the scratch directory for the test build, and remove it on exit.
scratch_path=$(mktemp -d);
if [ $? -ne 0 ]; then
  echo "Could not create the scratch directory!";
  exit 1;
fi;
trap 'rm -rf "$scratch_path";' EXIT;

# Where the stub compiler records the arguments it receives.
GCC_LOG="$scratch_path/gcc-arguments.log";
export GCC_LOG;

# Copy the code the build script searches into the scratch directory.
cp -a "$PROJECT_PATH/include" "$PROJECT_PATH/tests" "$scratch_path/";
if [ $? -ne 0 ]; then
  echo "Could not copy the code into the scratch directory!";
  exit 1;
fi;

# Write the stub compiler: it does not compile. It records every argument
# in $GCC_LOG, and writes each -o target as a script that exits 0, so the
# build script runs to completion.
stub_path="$scratch_path/stub";
mkdir -p "$stub_path";
cat > "$stub_path/gcc" <<'STUB';
#!/bin/sh
# Record every argument, one per line.
for argument in "$@"; do
  printf '%s\n' "$argument" >> "$GCC_LOG";
done;

# Write each -o target, so the build script's moves and final run succeed.
previous_was_output=0;
for argument in "$@"; do
  if [ "$previous_was_output" -ne 0 ]; then
    printf '#!/bin/sh\nexit 0\n' > "$argument";
    chmod +x "$argument";
  fi;
  if [ "$argument" = "-o" ]; then
    previous_was_output=1;
  else
    previous_was_output=0;
  fi;
done;
exit 0;
STUB
if [ $? -ne 0 ]; then
  echo "Could not write the stub compiler!";
  exit 1;
fi;
chmod +x "$stub_path/gcc";

# Run the build script from the scratch directory, with the stub compiler
# first on the path. The subshell keeps the test's own directory unchanged.
(
  cd "$scratch_path" || exit 1;
  PATH="$stub_path:$PATH" "$BUILD_SCRIPT";
);
build_status=$?;
if [ $build_status -ne 0 ]; then
  echo "The build script failed under the stub compiler (exit $build_status)!";
  exit 1;
fi;

# Check the recorded arguments: no header file may reach gcc.
header_argument=$(grep '\.h$' "$GCC_LOG");
if [ -n "$header_argument" ]; then
  echo "The build script passed a header file to gcc:";
  echo "$header_argument";
  exit 1;
fi;

# Check the recorded arguments: every source file must reach gcc.
source_files=$(find "$scratch_path/include" "$scratch_path/tests" -type f -name "*.c" | sort);
if [ -z "$source_files" ]; then
  echo "The scratch copy holds no source files!";
  exit 1;
fi;
for source_file in $source_files; do
  grep -Fxq "$source_file" "$GCC_LOG";
  if [ $? -ne 0 ]; then
    echo "The build script did not pass a source file to gcc: $source_file";
    exit 1;
  fi;
done;

# The build script passed only the source files to gcc.
exit 0;
