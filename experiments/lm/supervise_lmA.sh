#!/bin/bash
# Runs the 5-fold LM to completion, resuming from the last good checkpoint after a runtime failure.
# A crash within 120 s of start = configuration error -> stop (no retry loop, no checkpoint deletion).
cd "/Users/md.hamidhosen/Downloads/Predicting Credit Card Fraud/experiments"
attempt=0
while [ ! -f lm/lmA/test_4.npy ] && [ $attempt -lt 10 ]; do
  attempt=$((attempt + 1)); t0=$(date +%s)
  echo "[supervisor] attempt $attempt $(date -u +%FT%T)" | tee -a lm/lmA_supervisor.log
  TAG=lmA MODEL=distilgpt2 DTYPE=bf16 BATCH=128 EPOCHS=4 LR=1.5e-4 REP_EPOCHS=20 REP_BATCH=64 K_OOF=8 K_TEST=4 SEED=42 \
    SCORE_BS=256 FIXED_T=72 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 \
    python3 lm_tf.py run --folds 0,1,2,3,4 >> lm/lmA_run.out 2>&1
  rc=$?; dt=$(( $(date +%s) - t0 ))
  echo "[supervisor] exit code $rc after ${dt}s $(date -u +%FT%T)" | tee -a lm/lmA_supervisor.log
  if [ $rc -ne 0 ] && [ $dt -lt 120 ]; then echo "[supervisor] STARTUP FAILURE - stopping" | tee -a lm/lmA_supervisor.log; exit 1; fi
  [ $rc -ne 0 ] && sleep 30
done
if [ -f lm/lmA/test_4.npy ]; then
  TAG=lmA python3 lm_tf.py collect >> lm/lmA_run.out 2>&1 && echo "[supervisor] COLLECTED" | tee -a lm/lmA_supervisor.log
else
  echo "[supervisor] GAVE UP" | tee -a lm/lmA_supervisor.log
fi
