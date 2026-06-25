#!/usr/bin/env python
"""Render a trained rmaddpg model on simple_spread."""
import sys
sys.path.insert(0, r'C:\Users\yangkunhao\.openclaw\workspace\code\maddpg')

import numpy as np
import torch
from offpolicy.config import get_config
from offpolicy.utils.util import get_cent_act_dim, get_dim_from_space
from offpolicy.envs.mpe.MPE_Env import MPEEnv
from offpolicy.envs.env_wrappers import DummyVecEnv

# === 参数设置 ===
parser = get_config()
# 跟训练时相同的参数
parser.add_argument('--scenario_name', type=str, default='simple_spread')
parser.add_argument('--num_landmarks', type=int, default=3)
parser.add_argument('--num_agents', type=int, default=3)
parser.add_argument('--use_same_share_obs', action='store_false', default=True)
parser.add_argument('--model_dir', type=str, default=None)
args = parser.parse_args([
    '--algorithm_name', 'rmaddpg',
    '--experiment_name', 'training_viz',
    '--env_name', 'MPE',
    '--scenario_name', 'simple_spread',
    '--num_agents', '3',
    '--num_landmarks', '3',
    '--episode_length', '25',
    '--use_wandb', 'False',
    '--cuda', 'False',
    '--share_policy', 'True',
])

device = torch.device("cpu")

# === 创建环境 ===
env = MPEEnv(args)
env.seed(42)
num_agents = args.num_agents

# === 创建策略 ===
if args.share_policy:
    from offpolicy.algorithms.r_maddpg.algorithm.rMADDPGPolicy import R_MADDPGPolicy as Policy
    from offpolicy.algorithms.r_maddpg.r_maddpg import R_MADDPG as TrainAlgo
    policy_info = {
        'policy_0': {
            "cent_obs_dim": get_dim_from_space(env.share_observation_space[0]),
            "cent_act_dim": get_cent_act_dim(env.action_space),
            "obs_space": env.observation_space[0],
            "share_obs_space": env.share_observation_space[0],
            "act_space": env.action_space[0]
        }
    }

    policy = Policy(args, policy_info, device)
    trainer = TrainAlgo(args, policy_info, policy, device)

    # === 加载模型 ===
    model_path = r'C:\Users\yangkunhao\.openclaw\workspace\code\maddpg\offpolicy\scripts\results\MPE\simple_spread\rmaddpg\training_viz'
    import os
    import glob
    if os.path.exists(model_path):
        # 找到最新的模型
        model_files = glob.glob(os.path.join(model_path, 'run*', 'models', 'policy_0_actor.pt'))
        if model_files:
            latest_model = max(model_files, key=os.path.getctime)
            print(f"Loading model from: {latest_model}")
            checkpoint = torch.load(latest_model, map_location=device)
            policy.actor.load_state_dict(checkpoint)
        else:
            print("No saved model found, using random policy.")
    else:
        print(f"No results found at {model_path}, using random policy.")

    # === 渲染几个 episodes ===
    trainer.prep_rollout()
    rnn_states = np.zeros((num_agents, policy.rnn_hidden_size), dtype=np.float32)
    last_acts = np.zeros((num_agents, policy.output_dim), dtype=np.float32)

    for ep in range(3):
        obs = env.reset()
        rnn_states.fill(0)
        last_acts.fill(0)
        total_reward = 0

        for step in range(args.episode_length):
            env.render()

            # 获取动作
            obs_batch = np.concatenate(obs).reshape(1, -1)
            acts_batch, rnn_states, _ = policy.get_actions(
                obs_batch, last_acts, rnn_states, explore=False)
            acts_batch = acts_batch if isinstance(acts_batch, np.ndarray) else acts_batch.cpu().detach().numpy()
            last_acts = acts_batch

            env_acts = [acts_batch[i] for i in range(num_agents)]
            obs, rewards, dones, infos = env.step([env_acts])
            total_reward += np.mean(rewards)

        print(f"Episode {ep+1}: total reward = {total_reward:.2f}")

    env.close()
    print("Done!")
