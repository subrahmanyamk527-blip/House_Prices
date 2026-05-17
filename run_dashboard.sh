#!/bin/bash

# Navigate to the project root
cd "$(dirname "$0")"

echo "🚀 Starting Utah Real Estate Dashboard..."

# 1. Install/Update requirements
echo "📦 Checking dependencies..."
./.venv/bin/python -m pip install -r requirements.txt --quiet

# 2. Launch Streamlit
echo "🖥️  Launching App..."
./.venv/bin/streamlit run project/app.py
