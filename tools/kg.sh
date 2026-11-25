#!/usr/bin/env bash
# Usage: bash tools/kg.sh <kaggle args...>   (uses token.txt; never prints it)
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export KAGGLE_API_TOKEN="$(tr -d '\r\n ' < "$DIR/token.txt")"
export PYTHONIOENCODING=utf-8
exec python3 -m kaggle "$@"
