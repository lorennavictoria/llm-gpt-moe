#!/usr/bin/env bash
python -u scripts/fetch_gutenberg_pt.py
python -u src/train.py --config configs/baseline.yaml
