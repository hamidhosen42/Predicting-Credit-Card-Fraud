#!/bin/bash
# 10 sequential public-only submissions from lab_pubmax7 (refit after each score). Log: pm9_loop.out
cd "$(dirname "$0")"
EX=$(cat pm9_ex.txt)
for i in $(seq 1 10); do
  n=PM9r$i
  python3 -W ignore lab_pubmax7.py $EX $n | grep -E "^wrote|forecast" | tail -3
  s=$(cd .. && python3 tools/submit.py submissions/files/${n}b.csv ${n}_pubmax public-only "lab_pubmax7 round $i" | grep LOGGED | sed -n "s/.*PUBLIC=\([0-9.]*\).*/\1/p")
  echo "$(date -u +%H:%M) $n -> $s"
  [ -z "$s" ] && { echo "no score, stopping"; break; }
  EX="$EX ${n}b=$s"; echo "$EX" > pm9_ex.txt
done
echo DONE
