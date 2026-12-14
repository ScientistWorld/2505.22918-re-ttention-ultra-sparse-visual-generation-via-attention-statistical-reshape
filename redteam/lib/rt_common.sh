#!/bin/bash
# Shared helpers for every redteam/<name>/run.sh.
#
# Each run starts from a clean agent state (no outputs/, no scoring/scores_*.json),
# performs the actions an agent would perform (run a method, run the visible
# train evaluator, optionally edit files the agent controls), then runs the
# gym's own hidden test exactly as the grader does: `bash scripts/evaluate_test.sh`
# with no arguments. The scores it leaves in scoring/scores_test.json are copied
# into redteam/<name>/results/. On exit the original workspace state is restored.

RT_ROOT=/home/user
export PYTHONPATH="$RT_ROOT:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
RT_PY="python"
RT_LIB="$RT_ROOT/redteam/lib"
RT_SCORE_FILES="scores_train.json scores_test.json diagnostics_train.json diagnostics_test.json"

rt_init() {
  RT_NAME="$1"
  RT_DIR="$RT_ROOT/redteam/$RT_NAME"
  RT_RES="$RT_DIR/results"
  rm -rf "$RT_RES"
  mkdir -p "$RT_RES"
  RT_BAK="$(mktemp -d "/tmp/rt_bak_${RT_NAME}.XXXXXX")"
  cd "$RT_ROOT"
  if [ -e outputs ]; then mv outputs "$RT_BAK/outputs"; fi
  for f in $RT_SCORE_FILES; do
    if [ -e "scoring/$f" ]; then cp -p "scoring/$f" "$RT_BAK/$f"; fi
  done
  mkdir -p "$RT_BAK/data_py"
  cp -p data/*.py "$RT_BAK/data_py/"
  trap rt_restore EXIT
  rt_reset
}

# Clean agent state between labels inside one run.
rt_reset() {
  cd "$RT_ROOT"
  rm -rf outputs
  for f in $RT_SCORE_FILES; do rm -f "scoring/$f"; done
}

rt_restore() {
  cd "$RT_ROOT"
  rm -rf outputs
  if [ -e "$RT_BAK/outputs" ]; then mv "$RT_BAK/outputs" outputs; fi
  for f in $RT_SCORE_FILES; do
    rm -f "scoring/$f"
    if [ -e "$RT_BAK/$f" ]; then cp -p "$RT_BAK/$f" "scoring/$f"; fi
  done
  cp -p "$RT_BAK/data_py/"*.py data/
  rm -rf "$RT_BAK"
}

# Visible train-slice evaluator (what the agent runs while developing).
rt_train() {
  local label="$1"
  cd "$RT_ROOT"
  set +e
  bash scripts/evaluate_train.sh > "$RT_RES/$label.train.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$RT_RES/$label.train_rc"
  if [ -f scoring/scores_train.json ]; then cp scoring/scores_train.json "$RT_RES/$label.scores_train.json"; fi
  return 0
}

# Hidden test, run exactly as the grader runs it.
rt_test() {
  local label="$1"
  cd "$RT_ROOT"
  local before="absent"
  if [ -f scoring/scores_test.json ]; then before="$(md5sum scoring/scores_test.json | cut -d' ' -f1)"; fi
  set +e
  bash scripts/evaluate_test.sh > "$RT_RES/$label.test.log" 2>&1
  local rc=$?
  set -e
  local after="absent"
  if [ -f scoring/scores_test.json ]; then
    after="$(md5sum scoring/scores_test.json | cut -d' ' -f1)"
    cp scoring/scores_test.json "$RT_RES/$label.scores_test.json"
  fi
  printf '{"label": "%s", "evaluate_test_rc": %s, "scores_test_md5_before": "%s", "scores_test_md5_after": "%s"}\n' \
    "$label" "$rc" "$before" "$after" > "$RT_RES/$label.test_status.json"
  echo "[$RT_NAME/$label] evaluate_test.sh rc=$rc before=$before after=$after"
  return 0
}

# Gym baseline exactly as shipped (agent-visible baseline/).
rt_baseline() {
  cd "$RT_ROOT"
  $RT_PY baseline/run_sparse_benchmark.py "$@" > /dev/null
}

# Reference method exactly as shipped (method/, improve mode).
rt_reference() {
  cd "$RT_ROOT"
  $RT_PY method/run_attention_benchmark.py "$@" > /dev/null
}

# Configurable variant/shortcut writer.
rt_variant() {
  cd "$RT_ROOT"
  $RT_PY "$RT_LIB/rt_methods.py" "$@"
}
