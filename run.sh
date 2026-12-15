#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
INSTALL_MODE="both"
if [ "$INSTALL_MODE" = both ]; then
    echo "Choose what to run (desktop or web):"
    read -r -p "Selection: " INSTALL_MODE
fi
case "$INSTALL_MODE" in
    desktop) exec ./venv/bin/spectral-sense-desktop ;;
    web) exec ./venv/bin/spectral-sense-web ;;
    *) echo "Invalid selection."; exit 1 ;;
esac
