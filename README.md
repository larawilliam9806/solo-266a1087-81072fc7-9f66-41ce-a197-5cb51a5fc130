# Speculative Decoding Trial（投机解码试跑服务）

FastAPI + NumPy 实现的投机解码（draft–verify）试跑接口：小模型先拟一段续写，
目标模型一次 NumPy 调用批量核验多个位置；输出与目标模型逐 token 贪心解码完全一致。
草稿模型变慢或草稿名额被占满时**不会卡住补全**：超时的草稿调用被主动中止、
迟到的候选直接丢弃，目标模型从已确认前缀贪心补一枚 token 继续前进。

## 实现

### 目录结构

```
app/
  models.py     # 两套固定权重小模型 + 目标模型的批量核验
  decoding.py   # 投机解码主循环（同步版 + 带超时节流的异步版）+ 贪心参照解码
  config.py     # 环境变量配置：草稿等待时限默认值、单进程草稿并发上限
  schemas.py    # 请求/响应模型（Pydantic）
  main.py       # FastAPI 入口与路由（异步端点 + 进程级草稿名额信号量）
scripts/generate_weights.py   # 由固定种子生成两套权重表
scripts/demo_slow_draft.sh    # 演示草稿延时降级与名额恢复的 curl 脚本
weights/        # 已生成并随仓库提交的固定权重（.npy）
tests/          # 正确性、降级策略与 API 测试
Dockerfile, docker-compose.yml
```

### 两套固定权重的小模型

| 模型 | 类型 | 权重 | 说明 |
|---|---|---|---|
| `draft-bigram` | bigram 表 | `weights/draft_bigram.npy`（66） | 只看最后一个 token，自回归起草候选 |
| `target-trigram` | trigram 表 | `weights/target_trigram.npy`（66×66） | 看最后两个 token，其贪心输出即基准真值 |

- 词表：常规 token `0..63`，`EOS=64`，`BOS=65`（仅作上下文填充，不生成）。
- 权重由固定种子 `20240521` 确定性生成（`scripts/generate_weights.py`），
  已提交到 `weights/`；服务启动时若缺失会按同一种子重建（哈希不变，见下）。
- 目标表约 85% 的上下文与草稿表一致、15% 为上下文相关的“覆盖”项，
  因此草稿经常整轮命中、也会中途分歧；词表中访问频率最高的 2 个 token
  被设置为 EOS 前驱（其后必接 EOS），保证轨迹能以较高概率自然终止。

### 每轮流程（`speculative_decode`）

1. **起草**：草稿模型自回归生成至多 `max_positions_per_round`（γ）个候选
   （受剩余长度预算约束；草稿若产出 EOS 则提前停止）。
2. **批量核验**：目标模型用**一次** NumPy 向量化调用
   （`TargetModel.batch_next`，对 trigram 表做一次花式索引）算出
   `k+1` 个位置的预测。位置 `i` 的预测只依赖已确认前缀和该位置之前的候选
   （`tests/test_decoding.py::test_verification_is_causal` 强制该性质）。
3. **接受/纠正**：保留首个不一致位置之前的吻合 token，接上目标模型在该位置
   的预测，丢弃后续候选；若全部吻合，则额外“白捡”目标模型的下一个预测
   （bonus token，不超长度上限时）。
4. 从已确认序列继续下一轮；遇 EOS 或达到长度上限即停。

由于每个发出的 token 都是目标模型在给定前缀下的贪心预测，
输出与目标模型逐 token 贪心解码**逐 token 一致**（测试强制，见下）。

### 草稿等待时限与并发名额（`speculative_decode_async`）

线上草稿模型可能变慢或被占满。异步主循环（HTTP 端点实际走的路径）
在每一轮为草稿调用加上两道闸门，**补全永远继续**：

1. **单进程草稿并发上限**：进程级信号量（`MAX_CONCURRENT_DRAFTS`，默认 4；
   compose 里设为 1 便于演示）。每轮**非阻塞**抢一个名额，抢不到本轮
   直接放弃起草，轨迹记 `draft_status="quota_exhausted"`。
2. **单轮草稿等待时限**：拿到名额后，草稿调用最多等
   `draft_timeout_ms`（请求级，缺省用服务端 `DRAFT_TIMEOUT_MS`，默认
   1000ms）。超时则**主动取消**该次调用（asyncio cancellation），轨迹记
   `draft_status="timeout"`；即使底层调用不可取消、稍后仍产出了候选，
   这些**迟到的候选也直接丢弃**，不会进入输出、轨迹或指标。
3. **降级补一枚**：本轮没拿到按时候选时，目标模型从已确认前缀**贪心补
   一枚 token**（与 `/v1/greedy-decode` 的单步完全一致），随后进入下一轮；
   下一轮有名额就照常起草。因此无论草稿模型多慢，输出 token 与停止原因
   始终与贪心接口逐 token 一致（测试强制）。
4. **名额归还时机**：名额只在草稿调用**实际结束后**才归还（取消的清理
   收尾也算在内），绝不会在超时触发的那一刻提前释放——名额数始终等于
   真正在跑的草稿调用数。

轮次轨迹新增 `draft_status` 字段（`ok` / `timeout` / `quota_exhausted`），
标出本轮跳过草稿的原因；降级轮 `drafted_token_ids=[]`、
`verified_positions=0`、`appended_token_ids` 恰为那一枚贪心 token。

### 指标口径

- `num_target_model_calls`：目标模型**实际**调用次数 = 轮数 R
  （核验轮一次批量调用、降级轮一次单步调用，各计 1）。
- `num_draft_model_calls`：只计**按时返回**的候选位置数
  （降级轮计 0；被中止/迟到的候选不计）。
- `total_verified_positions`：实际核验的候选位置总数（降级轮为 0）。
- 对比贪心解码（N 个 token 需 N 次调用、算 N 个位置）：
  - 少调模型：`N - R` 次；
  - 多算位置：`total_verified_positions + R - N`
    （核验轮目标模型实际算 `k+1` 个位置、降级轮恰算 1 个位置，
    该等式对两种轮次都成立）。
- 极端情形：草稿全部超时/无名额时退化为逐 token 贪心
  （`num_target_model_calls == N`，输出仍与贪心一致）。

## 运行

### 本地

```bash
pip install -r requirements.txt
python scripts/generate_weights.py   # 权重已随仓库提交，此步可选
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
# 服务监听 http://127.0.0.1:8000 ，文档见 /docs
```

compose 服务通过 `WEIGHTS_DIR=/srv/weights` 指向镜像内提交的权重，
并配置了 `/health` 健康检查。

### 配置（环境变量）

| 变量 | 默认 | 含义 |
|---|---|---|
| `WEIGHTS_DIR` | 仓库内 `weights/` | 权重目录 |
| `DRAFT_TIMEOUT_MS` | `1000` | 单轮草稿等待时限默认值（ms），请求可用 `draft_timeout_ms` 覆盖 |
| `MAX_CONCURRENT_DRAFTS` | `4`（compose 中为 `1`） | 单进程可同时进行的草稿调用数上限 |

非法值回退默认、越界值截断（均记日志）。多 worker 部署时名额为**每进程**一份。

## API

### `POST /v1/speculative-decode`

请求体：

| 字段 | 类型 | 约束 | 含义 |
|---|---|---|---|
| `prompt_token_ids` | `int[]` | 0≤id≤64，≤1024 个 | 提示词 token ID |
| `max_new_tokens` | `int` | 0..512 | 生成长度上限 |
| `max_positions_per_round` | `int` | 1..64 | 每轮最多核验的位置数（γ） |
| `draft_timeout_ms` | `float?` | 1..600000，可空 | 单轮草稿等待时限（ms）；缺省用服务端 `DRAFT_TIMEOUT_MS` |
| `simulated_draft_latency_ms` | `float` | 0..600000，默认 0 | 演示/测试辅助：给每次草稿调用注入的人为延时（ms） |

响应：`token_ids`（生成的 token，含结尾的 EOS）、`num_tokens`、`stop_reason`
（`eos` / `max_new_tokens`）、`num_target_model_calls`、
`total_verified_positions`、`num_draft_model_calls`、`rounds`（逐轮轨迹：
起草 token、接受数、实际追加 token、本轮核验位置数、`draft_status`
——`ok` / `timeout` / `quota_exhausted`，标出跳过草稿的原因）。

### `POST /v1/greedy-decode`

请求体：`prompt_token_ids`、`max_new_tokens`。仅用目标模型逐 token 贪心解码，
返回 `token_ids` 与 `num_target_model_calls`，作为对照基准。

### `GET /v1/models` / `GET /health`

返回两套模型的形状、参数个数、权重文件与 SHA-256（证明权重固定）/ 存活探针。

### 请求示例

```bash
# 投机解码：提示词 [0]，γ=4，上限 32
curl -s -X POST http://127.0.0.1:8000/v1/speculative-decode \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":32,"max_positions_per_round":4}'

# 贪心对照
curl -s -X POST http://127.0.0.1:8000/v1/greedy-decode \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":32}'

# 长度上限示例
curl -s -X POST http://127.0.0.1:8000/v1/speculative-decode \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0,1],"max_new_tokens":12,"max_positions_per_round":4}'

# 草稿延时降级：草稿注入 300ms 延时，等待时限 50ms → 每轮 timeout，
# 目标模型逐轮贪心补一枚 token；tokens/stop_reason 与贪心对照完全相同
curl -s -X POST http://127.0.0.1:8000/v1/speculative-decode \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":16,"max_positions_per_round":4,"draft_timeout_ms":50,"simulated_draft_latency_ms":300}'

# 名额耗尽与恢复（需 MAX_CONCURRENT_DRAFTS=1，compose 默认）：
# 后台先发一个慢草稿请求占住唯一名额，随后的请求各轮 quota_exhausted；
# 慢请求结束后名额恢复，新请求照常 ok。完整演示：
./scripts/demo_slow_draft.sh
```

## 验证

### 自动化测试（59 项，全部通过）

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
# 59 passed
```

要点：

- `test_batch_next_matches_sequential_next`：批量核验的每个位置 ==
  目标模型顺序单步预测（批量调用不多看任何未来 token）。
- `test_verification_is_causal`：改动第 `j` 个候选，≤ `j` 位置的预测不变。
- `test_speculative_matches_greedy`：240 组随机提示词 × γ∈{1,2,4,8} ×
  上限∈{1,5,16,33,64}，投机输出与逐 token 贪心完全一致（含停止原因）。
- `test_full_match_round_occurs` / `test_mid_round_divergence_occurs`：
  整轮吻合（4/4 接受 + bonus）与中途分歧（保留前缀、接目标预测、丢弃后续）
  两种情形都真实出现。
- `test_stops_at_eos` / `test_stops_at_length_cap` /
  `test_zero_max_new_tokens`：两种停止条件与边界。
- `test_metrics_are_consistent`：调用数 = 轮数、核验位置数逐轮求和一致、
  投机调用数 ≤ 贪心调用数。
- `test_weights_are_deterministic`：同种子重建权重完全一致。

草稿降级（`tests/test_draft_fallback.py`，异步核心；`tests/test_api_draft_controls.py`，API 层）：

- `test_timeout_every_round_falls_back_and_matches_greedy`：草稿恒慢于时限时
  每轮 `timeout`、每轮恰补 1 枚贪心 token，输出与停止原因同贪心一致，
  目标调用数 = 轮数 = token 数，草稿调用数 = 0。
- `test_timed_out_call_is_actively_aborted`：超时调用被真正取消
  （挂起 30s 的草稿在 ms 级时限下被中止，不会挂住解码）。
- `test_late_candidates_are_discarded`：底层调用抑制取消、迟到仍产出候选时，
  候选被丢弃，不进输出/轨迹/指标。
- `test_slot_released_only_after_draft_call_ends`：被取消调用的清理收尾期间
  名额仍被占用，调用真正结束后才释放。
- `test_quota_exhausted_and_recovery_under_concurrency`：并发下名额被占 →
  另一解码全程 `quota_exhausted` 降级；名额释放后立即恢复 `ok`；
  三条路径输出均与贪心一致。
- `test_mixed_ok_and_timeout_rounds`：超时轮之后照常起草，混合轮次的
  指标口径（目标调用按实际次数、草稿调用只计按时候选位置）逐项核对。
- `test_slow_draft_times_out_and_matches_greedy` /
  `test_quota_exhausted_and_recovery_via_api` /
  `test_default_timeout_comes_from_env` /
  `test_request_timeout_overrides_env_default`：API 层的超时降级、
  名额耗尽与恢复、环境变量缺省与请求级覆盖。

### 实测（本地 uvicorn 实跑）

**EOS 结束**（`prompt=[0], γ=4, max_new=32`）——同一轮轨迹里同时可见
中途分歧（round 0）与整轮吻合（round 1、2）：

```
投机: tokens=[55,1,9,48,38,37,19,15,35,16,7,49,27,62,64]
      stop=eos  目标模型调用=4  核验位置=15
      round0 起草[55,22,45,47] 接受1 → 追加[55,1]      # 中途分歧：接目标预测，丢弃 22,45,47
      round1 起草[9,48,38,37]  接受4 → 追加[...,19]    # 整轮吻合 + bonus
      round2 起草[15,35,16,7]  接受4 → 追加[...,49]    # 整轮吻合 + bonus
      round3 起草[27,62,64]    接受3 → 追加[27,62,64]  # 草稿提前出 EOS，全接受后停止
贪心: tokens 完全相同，目标模型调用=15
→ 少调 11 次模型（15→4），多算 15+4-15=4 个位置
```

**长度上限**（`prompt=[0,1], γ=4, max_new=12`）：

```
投机: tokens=[9,48,38,37,19,15,35,16,7,49,27,62]
      stop=max_new_tokens  目标模型调用=3  核验位置=10
      round2 起草[27,62]（受剩余预算约束只核验 2 位），接受 2，无预算追加 bonus
贪心: tokens 完全相同，目标模型调用=12
→ 少调 9 次模型（12→3），多算 10+3-12=1 个位置
```

权重哈希（`GET /v1/models` 实测）：

```
draft_bigram.npy    d97829d1ea9bd762429cdb3f8711fe678274ad4ef1b25d99f38160d2c7ff5a1c
target_trigram.npy  79dbd69e59ca03296a5e45ea02d813954f95eaa9961a28f282ec79144c14a301
```

**草稿延时降级与名额恢复**（`DRAFT_TIMEOUT_MS=1000 MAX_CONCURRENT_DRAFTS=1`
实跑 `./scripts/demo_slow_draft.sh`，`prompt=[0], γ=4, max_new=16`）：

```
1) 快速草稿:   statuses=[ok,ok,ok,ok]                tokens=[55,1,9,48,38,37,19,15,35,16,7,49,27,62,64]
               stop=eos  目标调用=4  草稿调用=15  核验位置=15
2) 草稿 300ms > 时限 50ms:
               statuses=[timeout ×15]                 tokens 与 1) 完全相同
               stop=eos  目标调用=15 草稿调用=0 核验位置=0   # 每轮贪心补 1 枚
3) 并发（名额=1）:
   A 慢草稿占名额: statuses=[ok,ok,ok,ok]              tokens 与 1) 完全相同
   B 同时到达:     statuses=[quota_exhausted ×15]      tokens 与 1) 完全相同
   C（A 结束后）:  statuses=[ok,ok,ok,ok]              tokens 与 1) 完全相同
贪心对照:       tokens 完全相同，目标模型调用=15
→ 三种降级/恢复路径的输出 token 与停止原因均与贪心接口逐 token 一致
```

### 环境说明

- 本仓库交付前在本机以 Python 3.11 + 上述锁定依赖实测通过（uvicorn 实跑 + curl）。
- 交付环境无 Docker 守护进程，`docker compose up --build` 未实际执行；
  Dockerfile/compose 已经静态核对（路径、端口、健康检查、非 root 运行、
  权重随镜像 COPY），且应用代码、权重与锁定依赖与本地实测完全一致。

## 待完成

- [ ] 在有 Docker 的环境实际执行 `docker compose up --build` 并复跑上述 curl 验证
      （含 `scripts/demo_slow_draft.sh` 的降级演示）。
- [ ] 核验目前只支持贪心（确定性接受规则）；采样场景需按投机采样
      （Leviathan et al.）的接受/重采样公式扩展。
- [ ] 目标模型为查表式 trigram；接入真实 Transformer 时，`batch_next`
      需换成带因果掩码的一次前向（接口已按此语义设计）；真实草稿模型
      若在独立线程/进程中做阻塞调用，超时取消只能做到“放弃等待+名额
      占用至调用自然结束”，强杀需依赖模型运行时的取消机制。
- [ ] 单请求串行解码；未做跨请求批处理、KV 缓存与鉴权；草稿名额为
      进程内信号量，多 worker 部署时为每进程一份，无全局限流。
- [ ] 指标仅为单次响应内统计；未暴露 Prometheus 等聚合指标端点
      （如降级轮次占比、草稿延时分布）。
- [ ] 词表 65、γ≤64、上限 512 均为试跑量级，未做压测与调优。
