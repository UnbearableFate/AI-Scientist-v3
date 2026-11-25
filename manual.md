# 用 Claude 或 Codex 订阅驱动 AI-Scientist-v3

本文记录在这台机器（Ubuntu 24.04、x86_64、1× NVIDIA L4、NFS 的 `/home`）上，用 Claude 或 Codex 订阅启动
`agsci run` 的步骤。命令都在仓库根目录
`/home/yu/workspace/AI-Scientist-v3` 下执行。

> Claude（2026-11-24）：`examples/circpack`（CPU）用 Haiku 5.5 跑通了 investigation（2 个 cycle，最优分 2.634）。
> ablations、final_evaluation、post-hoc 降级，论文阶段失败，原因见第 9 节，都和环境无关。
> GPU 只验证到"容器里能看到 L4，`agsci doctor` 通过"，**还没有用 GPU 任务跑过完整流程**。
>
> 2026-11-25 已验证 Codex 的宿主机 ChatGPT 登录、Docker 镜像、LASR 的 `agsci doctor` 和启动脚本 `--dry-run`。
> 实际模型调用待验证。

---

## 0. 原理：订阅是怎么驱动容器里的 agent 的

- 流水线本身是 Python 进程，跑在宿主机上。每个需要 agent 的阶段（想法生成、改代码、写论文）会起一个 Docker 容器，
  通过 Headless 以 `--allow yolo` 运行镜像里的 Claude Code 或 Codex CLI。
- Claude Code 从仓库根目录的 `.env` 接收 `CLAUDE_CODE_OAUTH_TOKEN`。Codex CLI 使用宿主机的 ChatGPT 登录，
  流水线会从 `container.auth_root` 下复制 `.codex/auth.json` 到容器的运行目录。
- `HEADLESS_BILLING=subscription` 禁止在订阅额度用完时回退到按量付费。
- 评估（`evaluate.py`）不用 agent，不消耗订阅额度，只消耗本机算力。

---

## 1. 一次性准备

### 1.1 Python 环境

```bash
cd /home/yu/workspace/AI-Scientist-v3
uv sync                      # 创建 .venv，安装 agsci 命令
.venv/bin/agsci --help
```

### 1.2 Docker 权限

```bash
sudo usermod -aG docker $USER      # 需要 sudo
```

组变更要**重新登录**才在你的终端生效。重新登录之前，可以用 `sg docker -c '<命令>'` 临时以 docker 组身份运行。

### 1.3 构建 agent 镜像

```bash
sg docker -c 'docker build --network=host -t agentic-scientist/agent-cli:latest \
  -f src/docker/agent-cli/Dockerfile .'
```

约 4.95 GB，包含 texlive、chromium、draw.io 和各 agent CLI，首次构建要十几到几十分钟。镜像里的 Claude Code 版本固定为 2.1.285。

### 1.4 让 Docker 支持 GPU（只有 GPU 任务需要）

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker     # 写入 /etc/docker/daemon.json
sudo systemctl restart docker                          # 会中断正在运行的容器
```

验证（流水线就是按 GPU UUID 选卡的）：

```bash
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
sg docker -c "docker run --rm --gpus device=$UUID agentic-scientist/agent-cli:latest nvidia-smi -L"
.venv/bin/agsci doctor examples/circpack container.gpu_count=1    # 应显示 "container gpus  1 visible"
```

镜像里没有 CUDA 工具包和编译器，PyTorch 的 pip 轮子自带 CUDA 运行时，可以直接用；
Triton JIT、`torch.compile`、自定义 CUDA 扩展在容器里不能用（见第 8 节）。

### 1.5 Claude 订阅 token

**在另开的终端里做，不要在 Claude 会话里用 `!` 运行**，否则 token 会进入对话记录。

1. 生成长期 token：
   ```bash
   claude setup-token
   ```
   按提示在浏览器授权，终端会打印以 `sk-ant-oat` 开头的 token。
2. 创建 `.env`（权限 600，已在 `.gitignore` 里）：
   ```bash
   umask 077
   cat > .env <<'EOF'
   CLAUDE_CODE_OAUTH_TOKEN=
   HEADLESS_BILLING=subscription
   EOF
   ```
3. 把 token 写进去（粘贴时不回显，也不进 shell 历史）：
   ```bash
   read -rs -p 'token: ' T && sed -i "s|^CLAUDE_CODE_OAUTH_TOKEN=.*|CLAUDE_CODE_OAUTH_TOKEN=$T|" .env && unset T && echo done
   ```
4. 检查（只显示长度和格式）：
   ```bash
   awk -F= '/^CLAUDE_CODE_OAUTH_TOKEN=/{print length($2)" chars", ($2 ~ /^sk-ant-oat/ ? "OAuth format":"BAD")}' .env
   ```

注意：

- **token 必须写进 `.env`。** 只在 shell 里 `export` 不够：容器里的 agent 只读 `.env`。项目虽然有一个按变量名转发
  凭据的机制（`AGENT_CONTAINER_SECRET_PASSTHROUGH_KEYS`），但多个阶段会把它清空（`run.sh`、`idea.sh`、`task.sh`，
  ablations 一侧也会清掉外部传入的这类设置），不能依赖。只 export 的症状是 agent 日志里出现
  `Not logged in · Please run /login`。
- **`.env` 里不要放 `ANTHROPIC_API_KEY`、`AWS_*`。** Claude Code 会优先用 API key，`HEADLESS_BILLING=auto`
  时还可能回退到 Bedrock 付费。
- 如果你曾把 token `export` 进 `~/.bashrc`，写进 `.env` 之后请删掉那一行：环境变量里的
  `CLAUDE_CODE_OAUTH_TOKEN` 优先级高于平时的登录状态，之后所有新终端里的 `claude` 都会改用这个 token。
- 只用 `agent.name=claude`。订阅 token 是给官方 Claude Code 用的。

### 1.6 Claude 专用认证目录

默认会把 `~/.claude/.credentials.json` 复制进每个容器和运行目录。建一个空目录，让容器只用 `.env` 里的 token：

```bash
mkdir -p -m 700 ~/.config/agsci/auth-root
# 运行时加：container.auth_root=/home/yu/.config/agsci/auth-root
```

### 1.7 结果目录必须在本地盘，不能在 NFS 上

这台机器的 `/home` 是 NFS。流水线会创建权限为 700 的运行目录，Docker 守护进程（root）访问不了 NFS 上的这类目录，
报错 `error while creating mount source path ...: permission denied`。所以要把结果放到本地盘：

```bash
sudo install -d -m 755 -o root -g root /srv/agsci
sudo install -d -m 700 -o $(id -u) -g $(id -g) /srv/agsci/$USER
# 运行时加：paths.results_root=/srv/agsci/$USER/results
```

`/srv` 在本地盘（`/`，约 200 GB 可用），不是共享存储，也不一定有备份。重要结果在运行结束后复制回 `/home`。

### 1.8 Codex 订阅登录

在运行流水线的宿主机上，用 ChatGPT 账号登录 Codex CLI。已有登录时直接检查状态。

```bash
codex login
codex login status
test -r "$HOME/.codex/auth.json"
```

SSH 环境可在 ChatGPT 安全设置中开启设备码登录，然后运行 `codex login --device-auth`。
确认状态显示 `Logged in using ChatGPT`，且 `auth.json` 可读。使用系统钥匙串时，可在 `~/.codex/config.toml` 中设置
`cli_auth_credentials_store = "file"` 后重新登录，以便容器读取文件。请把 `auth.json` 当作密码保管。 [Codex 登录文档](https://developers.openai.com/codex/auth)

Codex 脚本使用 `container.auth_root="$HOME"`，因此认证文件的来源是 `$HOME/.codex/auth.json`。它在启动时设置
`HEADLESS_BILLING=subscription`，关闭按量付费回退。 [仓库计费说明](docs/agent_billing.md)

---

## 2. 运行前检查

### Claude

```bash
sg docker -c '.venv/bin/agsci doctor <任务目录> \
  container.auth_root=/home/yu/.config/agsci/auth-root'
```

通过标准：`0 failures`。`credentials  claude: CLAUDE_CODE_OAUTH_TOKEN` 和 `agent image` 都是 `ok`。
`cursor-agent/opencode/gemini/autoillustrate` 的警告可以忽略，`inspector frontend not built` 只影响网页界面
（`agsci inspect build` 构建）。

再预览一遍所有阶段的命令（不执行任何东西）：

```bash
sg docker -c '.venv/bin/agsci run <任务目录> --dry-run <同样的覆盖参数>'
```

### Codex

```bash
sg docker -c '.venv/bin/agsci doctor /home/yu/workspace/linear-attention-ssm-recall \
  agent.name=codex container.auth_root="$HOME" execution.phases=investigation'
sg docker -c './launch_lasr_codex.sh --dry-run'
```

确认 `doctor` 显示 `0 failures`，预览中显示 `Agent: codex` 和 `Phases: investigation`。登录状态以第 1.8 节的检查为准。

---

## 3. 启动脚本

### Claude

LASR 任务已有 [launch_lasr.sh](launch_lasr.sh)。

把下面保存成 `launch.sh`（改任务目录和参数）。几个细节是踩坑得来的：

- 不要在脚本里 `source ~/.bashrc` 再 `set -u`：`.bashrc` 不是为 `set -u` 写的，未定义变量会让脚本无声退出（0 行日志）。
  现在 token 在 `.env` 里，脚本根本不需要 source `.bashrc`。
- 用 `setsid` 启动，关掉终端或会话也不会中断。

```bash
#!/bin/bash
set -uo pipefail
cd /home/yu/workspace/AI-Scientist-v3 || exit 1
grep -q -E '^CLAUDE_CODE_OAUTH_TOKEN=sk-ant-oat' .env || { echo "token missing in .env" >&2; exit 3; }
exec .venv/bin/agsci run examples/circpack \
  paths.results_root=/srv/agsci/yu/results \
  container.auth_root=/home/yu/.config/agsci/auth-root \
  agent.model=claude-haiku-5-5 \
  agent.reasoning_effort=high \
  investigation.execution.max_idea_cycles=2 \
  ablations.execution.num_replications=1 \
  ablations.execution.max_evals_per_variant=2 \
  posthoc.execution.max_selected_analyses=1
```

启动（重新登录前需要 `sg docker`）：

```bash
chmod +x launch.sh
sg docker -c 'setsid -w bash ./launch.sh' > run.log 2>&1 &
tail -f run.log
```

### Codex

[launch_lasr_codex.sh](launch_lasr_codex.sh) 默认只跑一轮 LASR 调查。结果写入 `/srv/agsci/yu/results/linear-attention-ssm-recall/codex/`。

```bash
sg docker -c 'setsid -w ./launch_lasr_codex.sh' > run_lasr_codex.log 2>&1 &
tail -f run_lasr_codex.log
```

脚本末尾可以追加 `agsci run` 参数。例如传 `investigation.execution.max_idea_cycles=8` 跑八轮。
可选的 `review` 阶段和论文概念图的视觉增强各有独立的 API 调用。只用订阅时，可跳过 `review`，
并让概念图在无增强 API key 的环境中导出基础图。 [评审说明](docs/pipeline.md#commands) · [概念图配置](src/scripts/lib/concept_figure.sh#L604)

---

## 4. 模型与推理强度

| 参数 | 说明 |
|---|---|
| `agent.model=claude-haiku-5-5` | 便宜，适合测试流程 |
| `agent.model=claude-sonnet-5-5` | 日常研究的折中 |
| `agent.model=claude-opus-5-5` | 最强，也最费额度 |
| `agent.reasoning_effort=` | `low`、`medium`、`high`、`xhigh`、`max`（`max` 只支持 claude 和 codex） |

- **`max` 已放开（2026-11-25）。** 流水线校验（`src/investigation/config.py`、`src/scripts/lib/container_agent.sh`）
  已加入 `max`，只允许 `agent.name`/`agent.pool` 为 claude 或 codex。headless 本身不认 `max`，镜像构建时会打补丁
  `src/docker/agent-cli/headless-max-effort.patch`，所以**改完要重建镜像**（1.3 节的 `docker build`）。
  论文阶段的概念图（autoillustrate）最高只到 `xhigh`，`max` 会在那里自动降为 `xhigh`。
  非容器模式（`container.enabled=false`）走 npx 拉的原版 headless，仍不支持 `max`。
  已验证（2026-11-25，`examples/circpack`，investigation 1 个 cycle）：`claude-haiku-5-5` + `max` 跑通（最优 2.63，
  12 分 37 秒）；codex `gpt-6-luna` + `max` 跑通（最优 2.44，12 分 58 秒）。gpt-6-luna 需要镜像里的 Codex ≥ 0.172.0，
  旧的 0.153.4 会报 `model is not supported when using Codex with a ChatGPT account`，Dockerfile 已升到 0.172.0。
- 镜像里的 Claude Code 2.1.285 不认识较新的模型 ID，会打印 `isn't described by this version's model catalog`
  的警告，但调用正常，可以忽略。
- 不指定 `agent.model` 时用 Claude Code 自己的默认模型。
- Codex 启动脚本使用 Headless 为 Codex 选择的默认模型。可以追加 `agent.model=<订阅可用的模型 ID>` 指定模型。

---

## 5. 额度（订阅最容易出问题的地方）

- Claude 订阅有 5 小时窗口和每周两种上限，**和你平时交互用的 Claude Code 共用同一份额度**。
- Codex 调用计入登录账号的 Codex 用量，具体限额随 ChatGPT 套餐而异。 [Codex 套餐与用量](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan)
- 额度用完时 headless 以退出码 78 结束。任务起草阶段会直接停；investigation 把它当作一次失败的 idea 生成，
  达到次数上限后整个阶段失败。**目前没有"等额度重置后自动继续"**，需要手动续跑（第 7 节）。
- 并行 worker 会成倍消耗额度，从 `investigation.execution.workers=1` 开始。
- Opus + `xhigh` 的长 campaign（20 个 cycle、每个 cycle 若干次 agent 调用）一次用完 5 小时额度是可能的。
  先用 Haiku 小规模跑通，再换 Sonnet/Opus。
- 花费记录在 `<运行目录>/metrics/cost_summary.json`。里面的金额是 API 等价价格，不是订阅账单。

---

## 6. 准备你自己的研究任务

任务目录至少包含 `task.md`（含 `# Goal`、`# Rubrics`）、`evaluate.py`（打出 `combined_score`，越高越好）、
`capture.py`（从 `examples/circpack/capture.py` 复制）、`program_0/`（基线，必须 `correct: true`）。
`requirements.txt` 只能写 `name==version` 的固定版本。可以参考 `examples/circpack`。

最省事的方式是让 Claude 用仓库自带的两个 skill 帮你搭：

```bash
for skill in setup-task run-campaign; do
  mkdir -p ~/.claude/skills && ln -sfn "$PWD/skills/$skill" ~/.claude/skills/$skill
done
```

然后在 Claude Code 里说「用 setup-task skill 把 <目录> 做成任务」。它会问你指标、可编辑范围、规则和单次评估成本，
并真的跑一遍评估脚本来验证。启动和监控用 `run-campaign` skill。

写评估脚本时要记住：

- 打分必须由评估脚本自己完成，不能信任候选程序打印的数字，也不能让它读到测试数据。agent 会尽力提高分数，有漏洞就会被利用。
- 任务目录在评估时是只读的，输出写到 `--results_dir`，临时文件用 `tempfile`。
- 候选程序失败（崩溃、超时、违规）也要以退出码 0 结束，写 `correct: false` 和一个有限的最差分数。
- 手写任务**没有 `task_contract.json`**，所以不能跑 `final_evaluation` 阶段（见第 9 节）。

---

## 7. 监控、续跑、查看结果

结果目录为 `/srv/agsci/yu/results/<任务名>/<agent>/<运行ID>/`，其中 `<agent>` 为 `claude` 或 `codex`。

| 路径 | 内容 |
|---|---|
| `task/` | 开跑时复制的任务快照（原任务目录从不被修改） |
| `investigation/ideas/NN_*/program_1/src/` | 每个想法改出的代码，同目录有 `metrics.json`、`rubric_status.json` |
| `investigation/best_program_manifest.json` | 最优程序的路径和分数 |
| `investigation/memory.md`、`conclusions.md` | agent 的实验笔记和结论 |
| `ablations/`、`posthoc/`、`paper/` | 各阶段输出，论文在 `paper/paper.pdf` |
| `pipeline_events.jsonl`、`metrics/cost_summary.json` | 事件日志、花费 |

```bash
# 一屏状态摘要（run-campaign skill 里的脚本）
.venv/bin/python skills/run-campaign/scripts/campaign_status.py /srv/agsci/yu/results/<任务名>

# 网页浏览（首次需要先 build，要 node/npm）
.venv/bin/agsci inspect build && .venv/bin/agsci inspect start     # http://127.0.0.1:8765
```

**续跑：** 某个阶段失败时，流水线会在日志里打印 `Rerun the original command with these overrides:`，
把那些参数加在原命令后面即可，并且要保持同样的 agent、模型和 GPU 分配。例如只重做论文：

```bash
sg docker -c '.venv/bin/agsci run <任务目录> <原参数> execution.phases=paper \
  paths.run_dir=/srv/agsci/yu/results/<任务名>/claude/<运行ID>'
```

---

## 8. GPU 任务

在第 3 节的命令里加上：

```text
container.gpu_count=1
investigation.execution.harness_evaluated_attempts=true
investigation.execution.gpu_evaluation=true
```

- GPU 任务必须由 harness 评估（agent 只写程序，退出后 harness 跑一次 `evaluate.py`），所以上面两个开关要一起开。
- 评估在只读沙箱里跑：任务在 `/task-source`，`/tmp` 是 noexec，没有网络。外部数据必须放在任务目录里（会被复制进每次运行），
  或者改用 native 模式。
- 默认镜像没有 C 编译器，`torch.compile`、Triton JIT、自定义 CUDA 扩展用不了。
- 单次评估默认超时 2 小时，不够就加 `investigation.execution.harness_evaluation_timeout_seconds=`。
- 每个 ablation 变体默认重复 5 次，GPU 任务建议 `ablations.execution.num_replications=1` 并降低
  `ablations.execution.max_evals_per_variant`。
- **这台 L4 是共享的**：别的用户的训练任务可能占着显存和算力（2026-11-24 看到约 14 GB）。我们的任务要控制显存，
  训练耗时也会比独占时长；不要去干扰别人的进程。
- native 模式（`container.enabled=false`）能避开上述沙箱限制，但 agent 会以你的权限、`--allow yolo` 直接运行在宿主机上，
  并且会被拒绝运行 `task_drafting`、`final_evaluation`、`revision` 阶段。只在专用机器上使用。

---

## 9. 今天遇到的问题与解决

| 现象 | 原因 | 解决 |
|---|---|---|
| `permission denied while trying to connect to the docker API` | 不在 `docker` 组 | 1.2 节；重新登录前用 `sg docker -c` |
| `error while creating mount source path ... permission denied` | 结果目录在 NFS 的 `/home` 上 | 1.7 节，`paths.results_root` 指向本地盘 |
| 启动后日志为 0 行、立即退出 | 脚本里 `source ~/.bashrc` 后 `set -u` | 不 source `.bashrc`，token 放 `.env` |
| agent 日志 `Not logged in · Please run /login`，想法生成 `exit 1` | token 只在 shell 里，没进 `.env` | 1.5 节，写进 `.env` |
| `headless: unsupported reasoning effort: max` | 镜像是旧的，没打 headless 补丁 | 重建镜像（第 4 节） |
| ablations 降级：`Control control_best failed verification` | 第 1 步要 agent 给程序加"分析输出"代码，弱模型写不完整；对照组不过，其余变体全部停掉 | 换 Sonnet/Opus 再跑 ablations |
| `final evaluation failed: invalid task contract` | 手写任务没有 `task_contract.json` | 手写任务的 phases 去掉 `final_evaluation`：`'execution.phases="investigation,ablations,posthoc,paper"'`（注意引号） |
| 论文阶段：`strategy ... is not supportable from the grounded artifacts` | 只有 2 个 cycle、ablations 没数据，证据撑不起 8–9 页论文 | 提高 cycle 数，并确保 ablations 成功 |
| ablations 失败后 post-hoc 被跳过 | post-hoc 依赖 ablations 的证据 | 先修 ablations |

---

## 10. 这次对系统做的改动（便于以后清理）

- 把用户加入 `docker` 组（`/etc/group`）。
- 安装 `nvidia-container-toolkit`，新增 `/etc/apt/sources.list.d/nvidia-container-toolkit.list`、
  `/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg`、`/etc/docker/daemon.json`（nvidia runtime），重启过 Docker。
- 本地盘目录 `/srv/agsci/`（root 所有）和 `/srv/agsci/yu/`（700，用户所有）。
- `~/.config/agsci/auth-root/`（空目录）。
- 仓库里的 `.env`（权限 600，被 git 忽略）和本文件。
- `circpack` 测试运行的结果在 `/srv/agsci/yu/results/circpack/`，不需要的话可以删除。
