#!/usr/bin/sh

# Global Settings.
BASE_NAME='libloss';
MARCH=${MARCH:-native};   # The gcc -march target; the release workflow sets x86-64-v2.
FAMILY_WARNING_FLAGS='-Wextra -Werror=return-mismatch -Werror=int-conversion -Werror=implicit-function-declaration -Werror=incompatible-pointer-types -Wconversion -Wdouble-promotion -Wformat=2 -Wformat-overflow=2 -Wformat-truncation=2 -Wwrite-strings -Wcast-qual -Wmissing-prototypes -Wmissing-declarations -Wstrict-prototypes -Wold-style-definition -Wshadow -Wnull-dereference -Wcast-align=strict -Wpointer-arith -Wundef -Wvla -Walloca -Wredundant-decls -Wjump-misses-init -Wlogical-op -Wduplicated-cond -Wduplicated-branches -Winit-self -Warray-bounds=2 -Wshift-overflow=2 -Wstringop-overflow=4 -Wbad-function-cast -Wnested-externs';   # The family's gcc warnings, on top of -Wall -Werror -pedantic-errors.
PROJECT_PATH=$(pwd);
CODE_SEARCH_PATHS="$PROJECT_PATH/include $PROJECT_PATH/tests"; # The subdirectories that will contain all you source files (*.h, *.hpp, *.c, *.cpp, etc.)
BUILD_PATH="$PROJECT_PATH/build"; # This is the subdirectory where the compiler will create the binary files and the final executable.
BIN_PATH="$PROJECT_PATH/bin";
APP_NAME="$BASE_NAME.app";
APP_FILE="$BUILD_PATH/$APP_NAME";

# Ensure the libactivation dependency is installed locally: the derivatives in
# loss.h call its static inline functions.
if [ ! -f "$PROJECT_PATH/deps/activation.h" ]; then
  "$PROJECT_PATH/.github/install_from_remote.sh";
fi

# Get the source files to compile. Only the sources go to gcc: the headers
# are compiled through the sources that include them.
FILES_TO_COMPILE=$(find $CODE_SEARCH_PATHS -maxdepth 3 -type f -name "*.c" -not -path '*/\.*' | sed 's/^\.\///g' | sort);

# Go to the project folder.
cd $PROJECT_PATH;

# Clean up build and bin folder.
rm -rf $BUILD_PATH && mkdir -p $BUILD_PATH;
rm -rf $BIN_PATH && mkdir -p $BIN_PATH;

# Build the project.
cd $BUILD_PATH;

gcc -march="$MARCH" -ffp-contract=off -g -fpic -save-temps -Wall -Werror -std=c11 -pedantic-errors $FAMILY_WARNING_FLAGS -I"$PROJECT_PATH/deps" -o $APP_NAME $FILES_TO_COMPILE -lm;
if [ $? -ne 0 ]
then
  echo "Compile Failed!"
  exit 1
fi

# Give executable permissions to the APP.
if [ -f "$APP_FILE" ]; then
  chmod +w $APP_FILE;
fi

# The library is header-only: every function is static inline in include/loss.h,
# so there is no library code to archive; the build produces only the test app,
# and the release attaches the public header (issue #5).

# Move the executable to the bin directory.
mv $APP_NAME $BIN_PATH;

# Go back to the root of the project.
cd $PROJECT_PATH;

## Test the APP execution.
$BIN_PATH/$APP_NAME;
