#!/bin/bash
# Seed 1 only: Mamba state 16, 32, 64, 128, 256 and the LSTM.
# Jobs already queued or marked DONE/FAILED are skipped.
exec "$(cd "$(dirname "$0")" && pwd)/submit_sweep.sh" long 1
