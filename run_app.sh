#!/usr/bin/env bash
# AI Healthcare Support System - One-Click Application Launcher

echo "=================================================================="
echo "🩺 Starting AI-Enabled Multi-Disease Healthcare Support System..."
echo "=================================================================="

# Resolve script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Launch Streamlit web dashboard
python3 -m streamlit run app/app.py --server.port 8501 --server.headless false
