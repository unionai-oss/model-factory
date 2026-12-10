#!/usr/bin/env bash
# Launches hub_release.py for .github/workflows/hub-release.yml.
# Reads RELEASE, MODE, RUN_NAME, ABLATIONS, WAIT, INPUTS_FROM (optional) and FLYTE_API_KEY from the
# environment; run from model-factory-resource-tuner/.
set -euo pipefail

if [[ -z "${FLYTE_API_KEY:-}" ]]; then
  echo "::error::Secret DEMO_HOSTED_FLYTE_API_KEY is empty or missing on this repo." >&2
  exit 1
fi
# Flyte run names: lowercase letters, digits and dashes.
if [[ ! "${RUN_NAME}" =~ ^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$ ]]; then
  echo "::error::Run name '${RUN_NAME}' must be lowercase letters, digits and dashes." >&2
  exit 1
fi

args=(--release "${RELEASE}" --name "${RUN_NAME}")
case "${MODE}" in
  stage) ;;
  push) args+=(--push) ;;
  public) args+=(--push --public) ;;
  *) echo "::error::Unknown mode '${MODE}'." >&2; exit 1 ;;
esac
[[ "${ABLATIONS}" == "true" ]] || args+=(--no-ablations)
[[ "${WAIT}" == "true" ]] || args+=(--no-wait)
if [[ -n "${INPUTS_FROM:-}" ]]; then
  if [[ ! "${INPUTS_FROM}" =~ ^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$ ]]; then
    echo "::error::inputs_from '${INPUTS_FROM}' must be a Flyte run name." >&2
    exit 1
  fi
  args+=(--inputs-from "${INPUTS_FROM}")
fi

echo "hub_release.py ${args[*]}"
uv run python -u hub_release.py "${args[@]}"
