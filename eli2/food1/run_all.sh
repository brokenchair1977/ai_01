#!/bin/bash
cd "$(dirname "$0")"
for m in SIGNAL ENERGY CYCLES CYCLES+drive COMMIT COMMIT+drive QUIET QUIET+drive NONE; do ~/venvs/science/bin/python evo.py "$m" 20 >> evo_all.log 2>&1; done
echo DONE >> evo_all.log
