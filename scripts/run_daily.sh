#!/usr/bin/env bash
# Daily job: incremental data update + predictions with the saved models.
# Retrains the models on Saturdays. Intended for cron, e.g. (IST, after the
# Hugging Face dataset is updated with the day's NSE files, ~19:00-22:00):
#   30 22 * * 1-5 /path/to/sma-zoomcamp-nse-project/scripts/run_daily.sh
#   0  10 * * 6   /path/to/sma-zoomcamp-nse-project/scripts/run_daily.sh --retrain
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"   # cron has a minimal PATH
mkdir -p data/logs
LOG="data/logs/run_$(date +%Y%m%d_%H%M%S).log"

if [[ "${1:-}" == "--retrain" ]]; then
  uv run sma-nse --regime download >"$LOG" 2>&1
else
  uv run sma-nse --regime download --no-train >"$LOG" 2>&1
fi
echo "finished: $LOG"
