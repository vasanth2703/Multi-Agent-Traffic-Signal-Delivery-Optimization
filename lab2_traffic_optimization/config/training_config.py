"""
Training configuration for multi-agent RL algorithms
"""

# MAPPO Configuration
MAPPO_CONFIG = {
    'learning_rate': 3e-4,
    'batch_size': 256,
    'n_epochs': 10,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_range': 0.2,
    'ent_coef': 0.01,
    'vf_coef': 0.5,
    'max_grad_norm': 0.5,
    'target_kl': 0.01
}

# QMIX Configuration
QMIX_CONFIG = {
    'learning_rate': 5e-4,
    'buffer_size': 50000,
    'batch_size': 32,
    'gamma': 0.99,
    'tau': 0.005,
    'epsilon_start': 1.0,
    'epsilon_end': 0.05,
    'epsilon_decay': 0.995,
    'target_update_freq': 200,
    'mixing_embed_dim': 32
}

# Hierarchical RL Configuration
HIERARCHICAL_CONFIG = {
    'high_level_freq': 10,  # dispatcher acts every K steps
    'low_level_lr': 3e-4,
    'high_level_lr': 1e-4,
    'intrinsic_reward_weight': 0.1,
    'goal_embedding_dim': 16
}

# Training parameters
TRAINING_CONFIG = {
    'total_timesteps': 1000000,
    'eval_freq': 10000,
    'save_freq': 50000,
    'log_interval': 1000,
    'n_eval_episodes': 10,
    'seed': 42
}

# Environment parameters
ENV_CONFIG = {
    'episode_length': 1000,
    'render_mode': None,
    'record_video': False,
    'video_freq': 50000
}

# Logging and monitoring
LOGGING_CONFIG = {
    'use_wandb': True,
    'project_name': 'traffic_optimization',
    'experiment_name': 'mappo_baseline',
    'log_dir': './logs',
    'save_dir': './models'
}