#!/bin/bash
# Seed 1 only, billed to ds_ga_1011-2026fa on partition c12m85-a100-1.
# Jobs already queued or marked DONE/FAILED are skipped.
exec "$(cd "$(dirname "$0")" && pwd)/submit_sweep.sh" long 1
