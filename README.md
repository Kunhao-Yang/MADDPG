# MADDPG - Multi-Agent Deep Deterministic Policy Gradient

基于 [marlbenchmark/off-policy](https://github.com/marlbenchmark/off-policy) 的多智能体强化学习实现。

## 支持的算法

| 算法 | 说明 |
|:---|:---|
| **MADDPG** | Multi-Agent DDPG (MLP) |
| **RMADDPG** | Multi-Agent DDPG (RNN) |
| **MATD3** | Multi-Agent TD3 (MLP) |
| **RMATD3** | Multi-Agent TD3 (RNN) |
| **MASAC** | Multi-Agent SAC (MLP) |
| **RMASAC** | Multi-Agent SAC (RNN) |
| **QMIX** | QMIX (MLP) |
| **VDN** | VDN (MLP) |

## 支持的环境

- Multi-Agent Particle Environments (MPE)
- StarCraft Multi-Agent Challenge (SMAC)

## 安装

```bash
# 创建环境 (可选 conda)
conda create -n maddpg python=3.9 -y
conda activate maddpg

# 安装 PyTorch (CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 安装项目
cd maddpg
pip install -e .

# 安装额外依赖
pip install setproctitle
pip install wandb tensorboardX
```

## 快速开始 - MPE 环境

### 训练（simple_spread）

```bash
python offpolicy/scripts/train/train_mpe.py \
  --algorithm_name "rmaddpg" \
  --experiment_name "my_maddpg" \
  --env_name "MPE" \
  --scenario_name "simple_spread" \
  --num_agents 3 \
  --num_landmarks 3 \
  --n_rollout_threads 1 \
  --episode_length 25 \
  --num_env_steps 100000 \
  --buffer_size 5000 \
  --use_ReLU \
  --gain 0.01 \
  --lr 7e-4 \
  --critic_lr 7e-4 \
  --use_wandb False \
  --cuda False \
  --share_policy True
```

- `rmaddpg` — 使用 RNN 的策略网络（推荐）
- `maddpg` — 使用 MLP 的策略网络（更快但不带时序信息）

### 其他可训练场景

| scenario_name | 说明 |
|:---|:---|
| `simple_spread` | 3个agent分散覆盖3个地标 |
| `simple_speaker_listener` | 说话者-听者协作 |
| `simple_reference` | 参考地标协作 |
| `simple_tag` | 捕食者-猎物 |

## 训练参数说明

| 参数 | 说明 |
|:---|:---|
| `--num_env_steps` | 训练总步数 (默认2000000) |
| `--episode_length` | 每局最大步数 |
| `--buffer_size` | 经验回放池大小 |
| `--batch_size` | 训练batch大小 |
| `--lr` | 学习率 |
| `--use_wandb` | 是否使用wandb，False则用tensorboard |
| `--share_policy` | 是否共享策略网络 |

## 结果存储

训练日志和模型保存在：
```
offpolicy/scripts/results/MPE/{scenario}/{algorithm}/{experiment}/
```

## 参考资料

- 论文: [Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments](https://arxiv.org/abs/1706.02275)
- 原始代码: [marlbenchmark/off-policy](https://github.com/marlbenchmark/off-policy)
