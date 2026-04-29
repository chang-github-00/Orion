#!/bin/bash

# CellProfiler Tool Installation Script
echo "Installing CellProfiler tool..."

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="$SCRIPT_DIR/bin"

# Make script executable
chmod +x "$BIN_DIR/run_cellprofiler"

echo "✅ CellProfiler tool installed"
echo "Available command: run_cellprofiler"
