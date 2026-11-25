#!/bin/bash
# Launch the AI-Scientist-v3 investigation on ../linear-attention-ssm-recall (CPU task, Claude subscription).
# Start with:  sg docker -c 'setsid -w bash ./launch_lasr.sh' > run_lasr.log 2>&1 &
# Do not source ~/.bashrc here: with `set -u` it exits silently. The token lives in .env.
set -uo pipefail
cd /home/yu/workspace/AI-Scientist-v3 || exit 1
grep -q -E '^CLAUDE_CODE_OAUTH_TOKEN=sk-ant-oat' .env || { echo "token missing in .env" >&2; exit 3; }
exec .venv/bin/agsci run /home/yu/workspace/linear-attention-ssm-recall \
  paths.results_root=/srv/agsci/yu/results \
  container.auth_root=/home/yu/.config/agsci/auth-root \
  agent.name=claude \
  agent.model=claude-opus-5-5 \
  agent.reasoning_effort=xhigh \
  execution.phases=investigation \
  investigation.execution.max_idea_cycles=8 \
  investigation.execution.max_program_evals_per_attempt=3 \
  investigation.execution.workers=1 \
  "$@"
