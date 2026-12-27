#!/usr/bin/env bash
ENV_NAME="$1"
VERBOSE="$2"
if [ -n "$ENV_NAME" ]; then
  conda activate "$ENV_NAME"
fi
if [ "$VERBOSE" = "-v" ]; then
  python -m pytest -q -vv
else
  python -m pytest -q
fi
