#!/bin/bash
# P1t2 diagnostic sweep: V128 tissue other_tr2, vary COIN / POOL / UPK / sprout weight. Frozen with p1t2_run.py.
cd "$(dirname "$0")"; P=/Users/brian/ELI_Mac/.venv/bin/python
for cfg in "base:2:24:1024:1235" "coin0:0:24:1024:1235" "pool96:2:96:1024:1235" "upk4096:2:24:4096:1235" "w0mid:2:24:1024:32768" "coin0_pool96:0:96:1024:1235"; do
  IFS=: read tag c p u w <<< "$cfg"
  echo "== $tag COIN=$c POOL=$p UPK=$u W0SPR=$w"
  TAG=$tag COIN=$c POOL=$p UPK=$u W0SPR=$w ONLY=V128 S=64 $P -u p1t2_run.py | grep -E "tissue|DONE"
done
