#!/bin/bash
# Run one LASR investigation cycle using the Codex subscription.
# Start with: sg docker -c 'setsid -w ./launch_lasr_codex.sh' > run_lasr_codex.log 2>&1 &
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1

export HEADLESS_BILLING=subscription
unset AGENT_CHATGPT_SUBSCRIPTION
exec .venv/bin/agsci run /home/yu/workspace/linear-attention-ssm-recall \
  agent.name=codex \
  container.auth_root="$HOME" \
  paths.results_root=/srv/agsci/yu/results \
  execution.phases=investigation \
  investigation.execution.max_idea_cycles=1 \
  "$@"
