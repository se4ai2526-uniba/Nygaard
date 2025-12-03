#!/usr/bin/env bash
set -euo pipefail

# Script: run_api_curl_tests.sh
# Purpose: Execute the set of curl commands used in the pytest against the API
# and store the full response (headers + body) for each request

# Determine script directory and defaults
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=${BASE:-http://localhost:9001}
# Default OUT_DIR to the directory where this script is located
OUT_DIR=${OUT_DIR:-$SCRIPT_DIR}
mkdir -p "$OUT_DIR"

# timestamp helper (must be declared before use)
timestamp() { date -u +%Y%m%dT%H%M%SZ; }

# Single consolidated output file
RUN_TS=$(timestamp)
OUT_FILE="$OUT_DIR/api_curl_${RUN_TS}.txt"
echo "Output consolidated file: $OUT_FILE"

run() {
  local name="$1"
  shift
  echo "Running: $*"
  echo "---" >>"$OUT_FILE"
  echo "Test: $name" >>"$OUT_FILE"
  echo "Command: $*" >>"$OUT_FILE"
  echo "---- Response ----" >>"$OUT_FILE"
  if curl -s -i "$@" >>"$OUT_FILE"; then
    echo "[OK] appended to $OUT_FILE"
  else
    echo "[ERROR] appended to $OUT_FILE (non-zero exit)"
  fi
  RUN_INDEX=$((RUN_INDEX + 1))
}

RUN_INDEX=1

echo "Base URL: $BASE"
echo "Output directory: $OUT_DIR"

# --- Info endpoints ---
run models_get "$BASE/models" -X GET -H "Accept: application/json"
run languages_get "$BASE/languages" -X GET -H "Accept: application/json"

# --- OpenAPI / Docs ---
run openapi_json "$BASE/openapi.json" -X GET -H "Accept: application/json"
run docs_ui "$BASE/docs" -X GET
run redoc_ui "$BASE/redoc" -X GET

# --- Predict: Valid requests ---
run predict_single_text "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":["This method calculates fibonacci"],"language":"python","model_type":"catboost"}'

run predict_multiple_texts "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":["This method calculates fibonacci","TODO: fix this bug"],"language":"python","model_type":"catboost"}'

run predict_default_model "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":["Test comment"],"language":"python"}'

# --- Predict: Validation/Error cases ---
run predict_missing_texts "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"language":"python","model_type":"catboost"}'
run predict_missing_language "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":["Test comment"],"model_type":"catboost"}'
run predict_empty_texts "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":[],"language":"python","model_type":"catboost"}'
run predict_invalid_language "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":["Test comment"],"language":"javascript","model_type":"catboost"}'
run predict_invalid_model "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":["Test comment"],"language":"python","model_type":"random_forest"}'
run predict_extra_field "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":["Test comment"],"language":"python","model_type":"catboost","extra_field":"should_be_rejected"}'
run predict_texts_string "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":"single string instead of list","language":"python","model_type":"catboost"}'
run predict_texts_nonstring "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":[123,456],"language":"python","model_type":"catboost"}'
run predict_texts_null "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":null,"language":"python","model_type":"catboost"}'
run predict_invalid_json "$BASE/predict" -X POST -H "Content-Type: application/json" --data-binary 'not valid json{'

# --- Edge cases ---
# Long text using python to generate JSON body
LONG_JSON=$(python3 - <<'PY'
import json
payload={
  "texts": ["This is a test comment. "*1000],
  "language": "python",
  "model_type": "catboost"
}
print(json.dumps(payload))
PY
)
run predict_long_text "$BASE/predict" -X POST -H "Content-Type: application/json" -d "$LONG_JSON"

run predict_special_chars "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":["// Comment with @annotation","/* Multi-line \n comment */","# TODO: Fix <bug> & test","Comment with émojis 🚀"],"language":"java","model_type":"catboost"}'
run predict_empty_string "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":[""],"language":"python","model_type":"catboost"}'
run predict_whitespace "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":["   \t\n   "],"language":"python","model_type":"catboost"}'

# --- Error handling & HTTP checks ---
run nonexistent_endpoint "$BASE/nonexistent" -X GET
run wrong_method_models "$BASE/models" -X POST -H "Content-Type: application/json" -d '{}'
run wrong_method_predict "$BASE/predict" -X GET

# --- Concurrency / Background examples ---
echo "Starting concurrent requests (background). Output files will be created per request."
for i in {1..10}; do
  run "concurrent_models_$i" "$BASE/models" -X GET -H "Accept: application/json" &
  run "concurrent_predict_$i" "$BASE/predict" -X POST -H "Content-Type: application/json" -d '{"texts":["Concurrent test"],"language":"python","model_type":"catboost"}' &
done
wait

echo "Done. Results saved in $OUT_DIR"
