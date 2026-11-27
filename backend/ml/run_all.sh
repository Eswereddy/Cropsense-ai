#!/usr/bin/env bash
# Full experimental protocol (paper Sec. VI). Run from backend/:  bash ml/run_all.sh /path/to/PlantVillage/color [/path/to/field_images]
set -euo pipefail
DATA="${1:?usage: run_all.sh <plantvillage-imagefolder> [external-field-folder]}"
EXT="${2:-}"

python -m ml.train_vision --data "$DATA" --backbone efficientnet_b0 --seed 0
python -m ml.train_yield --seeds 5                       # use --csv data/real.csv once you have real field data
python -m ml.eval_vision ${EXT:+--external "$EXT"}
python -m ml.eval_yield --seeds 5
python -m ml.eval_explain --n-images 100 --n-farms 60
echo "Done. Results in reports/metrics.json and reports/fig_reliability.png (shown in the app's Research tab)."
