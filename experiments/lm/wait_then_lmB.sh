#!/bin/bash
# Wait for the user's other MPS job (PID 12598, run_m2.sh: train+eval+submission) to exit, then run lmB.
cd "/Users/md.hamidhosen/Downloads/Predicting Credit Card Fraud/experiments"
echo "[waiter] waiting for PID 12598 $(date -u +%FT%T)" >> lm/lmB_supervisor.log
while kill -0 12598 2>/dev/null; do sleep 120; done
echo "[waiter] PID 12598 gone, starting lmB $(date -u +%FT%T)" >> lm/lmB_supervisor.log
caffeinate -i bash lm/supervise_lmB.sh
