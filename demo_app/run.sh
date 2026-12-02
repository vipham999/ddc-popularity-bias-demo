#!/usr/bin/env bash
# Khởi chạy demo DDC (Amazon-Book). Chạy từ bất kỳ đâu.
set -e
cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/python ]; then
  python3 -m venv --system-site-packages .venv
  .venv/bin/pip install -q streamlit plotly torch numpy pandas
fi
if [ ! -f demo_app/cache/summary.json ]; then
  .venv/bin/python demo_app/precompute.py
fi
exec .venv/bin/streamlit run demo_app/app.py --browser.gatherUsageStats false
