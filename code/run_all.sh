#!/usr/bin/env bash
# Reproduces the models and results of "When Feedback Lags: An Active-Inference Model of Decision-Making in Remote Car
# Following" from ../data:   pip install -r requirements.txt   then   ./run_all.sh   (JOBS=4 ./run_all.sh trains 4 models
# at a time, 2 threads each). One CPU core needs about 15 h, almost all of it for the 61 training jobs of s2b.
# Results go to ../outputs, fitted models and logs to ../runs (AIF_DATA, AIF_OUT, AIF_RUNS change these locations).
# The data format is described in core.load_all. With the thread settings below, all steps except model training
# (s2b, s5) reproduce the published numbers exactly; training differs between runs in the last digits.
set -euo pipefail
cd "$(dirname "$0")"
export PY=${PYTHON:-python3}
JOBS=${JOBS:-1}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TORCH_THREADS=${TORCH_THREADS:-2}
export LOGS=${AIF_RUNS:-../runs}/logs
mkdir -p "$LOGS"
run() { echo "== $*"; "$PY" "$@"; }

# s1: behaviour under low versus high latency; serial dependence of the commands (Results 3.3)
run s1_behavior.py

# s2a: per fold, observation bins, contexts, action modes, latency filter and habit prior (fold 0 = reference model,
#      all 30 participants; folds 1-5 = cross-validation)
# s2b: parameter learning for the reference model, the full model and its ablations in folds 1-5, and the
#      sensitivity settings in folds 1-5
run s2a_fold_setup.py 0 1 2 3 4 5
train_jobs() {
  echo "0 full"
  for f in 1 2 3 4 5; do
    for v in full nohabit nolat noprag noepi; do echo "$f $v"; done
    for s in "--contexts 10" "--contexts 30" "--bins 5" "--bins 9" "--modes 10" "--modes 20" "--joint"; do echo "$f full $s"; done
  done
}
train_jobs | xargs -P "$JOBS" -I{} sh -c 'a="{}"; echo "== s2b_train.py $a"; "$PY" s2b_train.py $a > "$LOGS/s2b_$(echo $a | tr -d - | tr " " _).log" 2>&1'

# s3b, s3c: ablations with perception held fixed (3.1)
seq 1 5 | xargs -P "$JOBS" -I{} sh -c 'echo "== s3b_fixed_perception_ablation.py {}"; "$PY" s3b_fixed_perception_ablation.py {} > "$LOGS/s3b_fold{}.log" 2>&1'
# s3: Table 1; calibration, occupancy, ablations, parameters across folds (3.1); latency estimate, human braking (3.3)
run s3_evaluate_cv.py
run s3c_fixed_perception_summary.py
# s3d: posterior-predictive checks (3.1); braking of the model in free-running simulation (3.3)
run s3d_free_running.py

# s4: Tables 2 and 3, values plotted in Figures 2-5, preferences, inferred latency (3.2, 3.3)
run s4_reference.py
# s4b: latency effect on context occupancy versus context dynamics (3.3)
run s4b_occupancy_vs_dynamics.py

# s5, s5b: parameter recovery; s5c: recovery of the clustering (3.1)
run s5_recovery.py 1
run s5_recovery.py 2
run s5b_recovery_summary.py
run s5c_cluster_recovery.py

# s6: sensitivity settings (Methods)
run s6_sensitivity.py
# s7: context belief versus k-means (3.2); action prediction and policy entropy by latency (3.3); mutual information (Methods)
run s7_extra_numbers.py
echo "done: results in ${AIF_OUT:-../outputs}"
