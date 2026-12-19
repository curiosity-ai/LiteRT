#!/usr/bin/env bash
# Builds and tests the C# LiteRT port. Installs the .NET 11 SDK into ~/.dotnet if missing.
set -euo pipefail
cd "$(dirname "$0")"
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
if ! command -v dotnet >/dev/null 2>&1 || ! dotnet --list-sdks | grep -q '^11\.'; then
  if [ ! -x "$HOME/.dotnet/dotnet" ] || ! "$HOME/.dotnet/dotnet" --list-sdks | grep -q '^11\.'; then
    curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 11.0 --quality preview --install-dir "$HOME/.dotnet"
  fi
  export PATH="$HOME/.dotnet:$PATH"
fi
dotnet build -c Release LiteRT.slnx
dotnet test -c Release --no-build tests/LiteRT.Tests "$@"
