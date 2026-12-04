#!/usr/bin/env bash
# Wait for the 5,398-domain rmsf fetch to finish, then start the DSSP fetch.
# Rationale: both hit the same HuggingFace endpoint and share one bandwidth budget;
# running them together slowed the rmsf fetch from ~22 to ~2 domains/min.
set -u
cd "$(dirname "$0")/.."
while pgrep -f "60_fetch_all_[d]omains_rmsf" > /dev/null; do
  sleep 120
done
echo "$(date) rmsf fetch finished; starting DSSP" >> logs/chain.log
python3 -I code/65_fetch_dssp.py 6 >> logs/dssp_fetch.log 2>&1
echo "$(date) DSSP finished" >> logs/chain.log
