# Piper `pi0.5` 训练时 RTC（Training-Time RTC）接入与切换指南

> **当前线上默认状态（重要）**：本文档对应的全部必要代码已预埋至 `omah` 与 `suma`，但**默认完全关闭训练时 RTC**：
> - 训练默认 `policy.rtc_training_max_delay = 0`（标准 $\pi_{0.5}$ Flow Matching，与现有训练 100% 一致）
> - 推理默认 `--rtc-mode guided` / `RTC_MODE=guided`（**当前继续使用推理时引导 RTC**）
> - 只有当你未来显式使用 `--policy.rtc_training_max_delay > 0` 训练出新权重，并在推理侧设置 `RTC_MODE=trained`（或 `RTC_MODE=auto`）时，才会切入训练时 RTC。

---

## 1. 推理时 RTC vs 训练时 RTC 对比

| 维度 | 推理时 RTC（当前启用：`guided`） | 训练时 RTC（已预埋：`trained`） |
| :--- | :--- | :--- |
| 论文依据 | Real-Time Chunking (Black et al., 2025.06) | Training-Time Action Conditioning for Efficient RTC (Black et al., 2025.12, `arXiv:2512.05964`) |
| 对 Checkpoint 要求 | **任意**标准 `pi05` 权重（`rtc_training_max_delay = 0`） | 需用 `--policy.rtc_training_max_delay > 0` 训练或续训微调 |
| 核心机制 | 推理每一步去噪做一次 `autograd` 反向传播（VJP 伪逆引导，强制前缀贴合上一块残留） | 训练时随机采样前 $d \in [0, d_{\max}]$ 步为干净动作（$t_i = 0$），后缀 $i \ge d$ 正常加噪并仅对后缀算 MSE loss；推理时直接硬钉前 $d$ 步（`t=0`）并纯前向去噪 |
| 推理是否需要 `autograd` | 是（不能用 `torch.inference_mode()`） | **否**（全程 `torch.inference_mode()`） |
| `torch.compile` 实测（RTX 5060 Ti, 10-step） | 端到端模型 `142.8 ms`（冷启动双图编译 ~54 s） | 端到端模型 **`137.0 ms`**（单图编译仅 **17.4 s**，跨 `d=0..4` 波动仅 `0.6 ms`，0 次中途重编译） |
| 模型参数量变化 | 无 | **无（0 新增参数，完全复用 `pi05` 原有权重键，可直接从已有 30k checkpoint 续训适配）** |
| 延迟越界保护 | 按 `execution_horizon` 截断 | 若推理 `inference_delay > rtc_training_max_delay` 直接报错拦截，不静默降级 |

---

## 2. 已预埋代码与文件清单

所有修改文件均已在覆盖前自动备份：
- `omah` 备份：`~/piper_lerobot_web/backups/pre_ttrtc_20261124/`
- `suma` 备份：`/mnt/disk2/piper_lerobot/outputs/backups/pre_ttrtc_20261124/`

### 2.1 核心库改动（`omah:~/piper_lerobot_web/third_party/piper_lerobot` 与 `suma:/home/suma/piper_lerobot` 完全一致）
1. **`src/lerobot/policies/rtc/configuration_rtc.py`**
   - `RTCConfig` 新增 `mode: str = "guided"`（允许 `"guided"` / `"trained"`，默认 `"guided"`）。
2. **`src/lerobot/policies/pi05/configuration_pi05.py`**
   - `PI05Config` 新增 `rtc_training_max_delay: int = 0`（默认 `0` 关闭；校验 `0 <= rtc_training_max_delay < chunk_size`）。
   - 向后兼容：加载旧 checkpoint 的 `config.json`（无该字段）自动回落为 `0`。
3. **`src/lerobot/policies/pi05/modeling_pi05.py`**
   - `create_sinusoidal_pos_embedding`：同时支持 1D `[B]` 与 2D tokenwise `[B, T]` 时间步编码。
   - `_ensure_gemma_rmsnorm_supports_tokenwise_cond()`：在 `PaliGemmaWithExpertModel.__init__` 中幂等修补 `transformers.models.gemma.modeling_gemma.GemmaRMSNorm.forward`，将原无条件 `unsqueeze(1)` 改为 `if x.ndim == 3 and modulation.ndim == 2: modulation = modulation.unsqueeze(1)`。
     > 为什么要加这一层？`pi0.5` 的 Action Expert 用 **adaRMSNorm** 注入时间步。原版 `GemmaRMSNorm` 只支持 2D `[B, D]`，直接传 3D per-token `[B, T, D]` 会被扩成 4D 报错；放在 `modeling_pi05.py` 中动态修补可以免重建海光训练镜像 `lerobot-dcu-env:test`。
   - `_sample_rtc_prefix_mask(B, T, max_delay, device)`：每个样本独立采样 $d \sim \text{Uniform}\{0, 1, \dots, d_{\max}\}$ 生成前缀布尔掩码 `positions < d`（保留 $d=0$ 保证冷启动首块也受监督）。
   - `_prepare_trained_rtc_prefix(...)`：推理时校验 `0 <= inference_delay <= rtc_training_max_delay`，将 `prev_chunk_left_over` 按训练一致的方式右补零到 `max_action_dim=32`，生成干净前缀与掩码。
   - `PI05Pytorch.forward` & `PI05Policy.forward`：当 `rtc_training_max_delay > 0` 时，前缀 token 置 `token_time = 0`（注入干净 GT 动作），后缀正常插值，**MSE loss 与 `loss_per_dim` 严格仅对后缀 token 求平均**（避免因 $d$ 增大而人为拉低 loss/梯度量级）。
   - `PI05Pytorch.sample_actions`：当 `rtc_config.enabled` 且 `mode == "trained"` 时，校验 `rtc_training_max_delay > 0`，全程 `@torch.no_grad()`，循环每步恒定传入固定形状 2D `token_time [B, chunk_size]`（前 $d$ 步置 `0`、其余置 `time`）并将 `x_t[:, :d]` 硬钉为 `prev_chunk_left_over[:d]`，确保 `torch.compile` 全程仅编译单图、0 重编译。
   - `PI05Policy.init_rtc_processor`：启动阶段即拦截「对 `rtc_training_max_delay == 0` 权重启用 `mode='trained'`」的误配置。

### 2.2 推理服务端改动（`omah:~/piper_lerobot_web`）
1. **`server_openpi/server.py`**
   - 新增命令行参数 `--rtc-mode {guided,trained,auto}`，**默认 `guided`**：
     - `guided`：强制推理时 VJP 引导 RTC（当前线上行为）
     - `trained`：强制训练时 RTC；若加载的是标准权重（`rtc_training_max_delay == 0`）直接抛 `ValueError` 拒绝
     - `auto`：自动识别权重——若 `pi05` 权重的 `config.json` 中 `rtc_training_max_delay > 0` 则用 `trained`，否则用 `guided`（适合动态切换多模型场景）
   - `LeRobotPolicyWrapper.predict`：`trained` 模式直接走 `torch.inference_mode()`，彻底去掉 autograd 开销。
   - `metadata["rtc"]`、`/healthz`、单次响应 `resp["rtc"]` 及 `logs/requests_18100.jsonl` 均暴露 `rtc_mode` 与 `rtc_training_max_delay`。
2. **`run_server.sh`**
   - 新增环境变量 `RTC_MODE=${RTC_MODE:-guided}`（默认仍为推理时 `guided`）。

### 2.3 测试与训练模板
- 单元/集成测试：`omah:~/piper_lerobot_web/tests/test_training_time_rtc.py` 与 `suma:/home/suma/piper_lerobot/tests/test_training_time_rtc.py`
- `suma` 4×K100 启动模板：
  - `/mnt/disk2/piper_lerobot/outputs/scripts/launch_pi05_ttrtc_template.sh`
  - `/mnt/disk2/piper_lerobot/outputs/scripts/run_pi05_ttrtc_template.sh`

---

## 3. 超参数选型建议（针对 Piper `chunk_size=10 @ 10 Hz`）

训练时 RTC 的部署安全不等式（Black et al., 2025 & upstream LeRobot）：

$$d_{\text{infer}} \le d_{\max} \le s \le H - d_{\max}$$

其中 $H = \text{chunk\_size}$，$d_{\max} = \text{rtc\_training\_max\_delay}$，$s = \text{execution\_horizon}$。

| 场景 | `chunk_size` ($H$) | 推荐 `rtc_training_max_delay` ($d_{\max}$) | 推荐推理 `inference_delay` ($d$) | 推荐 `execution_horizon` ($s$) | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Piper 10 Hz（当前）** | `10`（1.0 s） | **`4`**（覆盖 0~400 ms） | `2`（200 ms 余量） | `5 ~ 6` | 实测 RTX 5060 Ti 推理 `~137 ms`（1.4 步），`d_max=4` 提供近 3× 抖动裕量，且训练时平均 80% token 参与后缀 loss |
| Piper 30 Hz（若将来升频） | `30`（1.0 s） | `8 ~ 10` | `4 ~ 5` | `15 ~ 20` | 保持 $d_{\max} \approx 0.3 H$ |
| 50 Hz 标准配置 | `50`（1.0 s） | `10 ~ 15` | `6 ~ 8` | `25 ~ 35` | 与官方论文一致 |

---

## 4. 后续如何启用训练时 RTC（完整操作步骤）

### 第一步：在海光 `suma`（`10.30.5.107`）训练支持训练时 RTC 的权重

因为训练时 RTC **不增加任何参数**，你有两条路线可选：

#### 路线 A（推荐先试，约 5.5 小时）：从已有 30k Checkpoint 续训 8k 步适配
直接以已经收敛的 `030000/pretrained_model` 为起点，用较低学习率适配 per-token 前缀条件化：

```bash
ssh omah 'ssh -o BatchMode=yes suma@10.30.5.107 "
  EXP_NAME=pi05_set_the_plates_sim_v2_ttrtc_ft8k \
  DATASET_DIR=/disk2/datasets/set_the_plates_sim_v2 \
  INIT_MODEL=/disk2/outputs/pi05_set_the_plates_sim_v2_30k/checkpoints/030000/pretrained_model \
  RTC_MAX_DELAY=4 STEPS=8000 WARMUP_STEPS=400 LR=1.0e-5 DECAY_LR=1.0e-6 SAVE_FREQ=2000 \
  bash /mnt/disk2/piper_lerobot/outputs/scripts/launch_pi05_ttrtc_template.sh
"'
```

*(若要对真机 333 集权重做同样适配，将 `DATASET_DIR` 换为真机数据集路径、`INIT_MODEL` 换为 `/disk2/outputs/pi05_real_all_mcap_20261119_base_30k_v1/checkpoints/030000/pretrained_model` 即可。)*

#### 路线 B（约 21 小时）：从 `pi05_base` 直接 30k 步端到端训练

```bash
ssh omah 'ssh -o BatchMode=yes suma@10.30.5.107 "
  EXP_NAME=pi05_set_the_plates_sim_v2_ttrtc_30k \
  DATASET_DIR=/disk2/datasets/set_the_plates_sim_v2 \
  INIT_MODEL=/workspace/piper_lerobot/models/pi05_base \
  RTC_MAX_DELAY=4 STEPS=30000 WARMUP_STEPS=1000 LR=2.5e-5 DECAY_LR=2.5e-6 SAVE_FREQ=5000 \
  bash /mnt/disk2/piper_lerobot/outputs/scripts/launch_pi05_ttrtc_template.sh
"'
```

训练完成后，检查产物 `pretrained_model/config.json` 中应包含：
```json
"rtc_training_max_delay": 4
```

> 训练日志会自动软链到 `/home/suma/piper_lerobot/outputs/logs/`，可在 `Piper LeLab` 的「训练监控」页直接看曲线。

---

### 第二步：将新 Checkpoint 同步到 `omah`

```bash
ssh omah '
  mkdir -p ~/piper_lerobot_web/checkpoints/pi05_set_the_plates_sim_v2_ttrtc_ft8k/008000
  rsync -avP suma@10.30.5.107:/mnt/disk2/piper_lerobot/outputs/pi05_set_the_plates_sim_v2_ttrtc_ft8k/checkpoints/008000/pretrained_model \
    ~/piper_lerobot_web/checkpoints/pi05_set_the_plates_sim_v2_ttrtc_ft8k/008000/
'
```

---

### 第三步：在 `omah:18100` 切换为训练时 RTC（或自动模式）

#### 方式 1：强制训练时 RTC（推荐用于专门评估新模型）
```bash
ssh omah 'cd ~/piper_lerobot_web && ./stop_server.sh && \
  CKPT=checkpoints/pi05_set_the_plates_sim_v2_ttrtc_ft8k/008000/pretrained_model \
  RTC_MODE=trained COMPILE=1 ./run_server.sh'
```

#### 方式 2：自动模式（适合在 Web UI 动态切换旧模型与新模型）
```bash
ssh omah 'cd ~/piper_lerobot_web && ./stop_server.sh && \
  RTC_MODE=auto COMPILE=1 ./run_server.sh'
```
在 `RTC_MODE=auto` 下：加载标准权重自动走 `guided`，切换到 `rtc_training_max_delay > 0` 的新权重自动切到 `trained`。

#### 校验是否生效
```bash
curl -s http://127.0.0.1:18100/healthz
```
预期关键字段：
```json
{"ok": true, "rtc": true, "rtc_mode": "trained", "rtc_training_max_delay": 4, "compiled": true}
```

#### 一键切回推理时 RTC（当前默认状态）
```bash
ssh omah 'cd ~/piper_lerobot_web && ./stop_server.sh && ./run_server.sh'
```
*(不传 `RTC_MODE` 时默认即为 `RTC_MODE=guided`、`COMPILE=1`。)*

---

## 5. 客户端（`motrix-edge` / `Piper LeLab`）注意事项

- **协议完全兼容**：客户端仍发送相同的 `rtc: {"executed": k, "inference_delay": d}`，无需改线协议。
- **唯一硬约束**：在 `trained` 模式下，`inference_delay` 必须满足 `0 <= d <= rtc_training_max_delay`（例如训练 `d_max=4` 时，客户端推荐设 `d=2`，最大不可超过 `4`）；超限会被服务端显式拒绝并返回错误信息，便于第一时间发现延迟配置异常。

---

## 6. 实测验证记录（2026-11-24）

1. **`omah` 单元测试**（`.venv/bin/python tests/test_training_time_rtc.py`）：**11 / 11 PASS**（含默认值、边界校验、旧 `030000` 权重向后兼容、1D/2D sinusoidal 编码一致性、`GemmaRMSNorm` 3D per-token 独立性、前缀采样/补零与越界拦截、`draccus` CLI 解析、`server.py` 参数与 metadata）。
2. **`suma` 训练容器测试**（`lerobot-dcu-env:test` 内跑 `test_training_time_rtc.py --core-only`）：**9 / 9 PASS**（确认 `--policy.rtc_training_max_delay=4` 在海光训练镜像中可直接被 `lerobot_train.py` 解析，默认仍为 `0`）。
3. **RTX 5060 Ti 真实 `pi0.5` GPU 端到端验证**：
   - 标准权重（`rtc_training_max_delay=0`）启用 `mode='trained'`：正确抛 `ValueError` 拦截。
   - 真实 `bfloat16` 训练前向 + 反向传播（含 `gradient_checkpointing` 与 `d=3` 前缀掩码）：前缀 loss 严格为 `0.0`，`action_in_proj` / `time_mlp_in` / `gemma_expert.layers.0.input_layernorm.dense` / `action_out_proj` 梯度均有限且非零。
   - `torch.compile(mode="default")` + `torch.inference_mode()` 跨 `d = 0, 1, 2, 3, 4`（及不同 `leftover` 长度 `0, 8, 7, 6, 5, 4`）实测：
     - 冷启动编译仅 **`17.4 s`**（单图同时覆盖 `d=0` 与 `d=1..4`）
     - 热态延迟：**min `136.8 ms` / median `137.0 ms` / max `137.4 ms`**（波动 `0.6 ms`，0 次中途重编译）
     - 前缀硬钉误差：`max|pred[:, :d] - prev[:d]| = 0.0`
     - `d=5 > max_delay=4`：正确抛 `ValueError` 拦截。
