#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

exec uv run --locked --env-file .env bash -c '
    set -euo pipefail

    mlflow_host=127.0.0.1
    mlflow_port=5001
    mlflow_dir=outputs/mlflow
    export MLFLOW_TRACKING_URI="http://$mlflow_host:$mlflow_port"

    if curl --noproxy "*" --fail --silent --max-time 1 "$MLFLOW_TRACKING_URI/health" >/dev/null; then
        printf "A server is already responding at %s. Stop it before starting this script.\n" "$MLFLOW_TRACKING_URI" >&2
        exit 1
    fi

    mkdir -p "$mlflow_dir"

    # Give MLflow its own process group so cleanup includes its server subprocess.
    set -m
    mlflow server \
        --host "$mlflow_host" --port "$mlflow_port" --workers 1 \
        --backend-store-uri "sqlite:///$mlflow_dir/tracking.db" \
        --artifacts-destination "$mlflow_dir/artifacts" &
    mlflow_pid=$!
    set +m

    stop_mlflow() {
        kill -TERM -- "-$mlflow_pid" 2>/dev/null || true
        wait "$mlflow_pid" 2>/dev/null || true
    }
    trap stop_mlflow EXIT
    trap "exit 130" INT
    trap "exit 143" TERM

    for ((attempt = 0; attempt < 30; attempt++)); do
        if ! kill -0 "$mlflow_pid" 2>/dev/null; then
            printf "MLflow exited during startup. Check the server log above.\n" >&2
            exit 1
        fi
        if curl --noproxy "*" --fail --silent --max-time 1 "$MLFLOW_TRACKING_URI/health" >/dev/null; then
            printf "MLflow dashboard: %s\n" "$MLFLOW_TRACKING_URI"
            jupyter lab "$@"
            exit
        fi
        sleep 1
    done

    printf "MLflow did not become ready at %s.\n" "$MLFLOW_TRACKING_URI" >&2
    exit 1
' start-lab "$@"
