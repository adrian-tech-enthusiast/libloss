#!/bin/bash
#
# @file install_from_remote.sh
# @brief Script to download the header-only dependencies from GitHub.
#
# The derivatives of the cross-entropy losses call the activation functions of
# the libactivation library. This script downloads its public header,
# activation.h, from the pinned release into the deps directory at the root of
# the project. The deps directory is ignored by git: the build uses the
# downloaded header, and no copy of it is committed.
#
# @usage
# Run this script from the root of the project:
#   .github/install_from_remote.sh;

# Determine the directory of the script.
SCRIPT_DIR=$(dirname "$(readlink -f "$0")");
# Root path of the project.
PROJECT_PATH=$(dirname "$SCRIPT_DIR");
# Directory where the dependency headers land.
DEPS_PATH="$PROJECT_PATH/deps";
# The pinned libactivation version; libactivation is header-only, like this library.
LIBACTIVATION_VERSION='v1.2.0';
LIBACTIVATION_HEADER_URL="https://github.com/adrian-tech-enthusiast/libactivation/releases/download/$LIBACTIVATION_VERSION/activation.h";

# Create the deps directory.
mkdir -p "$DEPS_PATH";

# Download the header from the pinned release.
echo "Downloading activation.h from the libactivation $LIBACTIVATION_VERSION release";
curl -L -f "$LIBACTIVATION_HEADER_URL" -o "$DEPS_PATH/activation.h";
if [ $? -ne 0 ]; then
  echo "Error: Failed to download activation.h";
  rm -f "$DEPS_PATH/activation.h";
  exit 1;
fi
