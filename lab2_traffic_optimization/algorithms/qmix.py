"""
QMIX algorithm implementation for multi-agent traffic optimization
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Any
from collections import deque
import random

try:
    from ..config.training_config import QMIX_CONFIG
except ImportError:
    # Fallback for when running as script
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config.training_config import QMIX_CONFIG


class QNetwork(nn.Module):
    """Q-network for individual agents"""
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
    def forward(self, obs):
        return self.network(obs)


class MixingNetwork(nn.Module):
    """Mixing network for QMIX"""
    
    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 32):
        super().__init__()
        
        self.n_agents = n_agents
        self.embed_dim = embed_dim
        
        # Hypernetworks for generating mixing network weights
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, n_agents * embed_dim)
        )
        
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        # Hypernetworks for biases
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1)
        )
        
    def forward(self, q_values, state):
        """
        Mix individual Q-values into global Q-value
        
        Args:
            q_values: [batch_size, n_agents] - Individual Q-values
            state: [batch_size, state_dim] - Global state
        """
        batch_size = q_values.size(0)
        
        # Generate mixing network weights
        w1 = torch.abs(self.hyper_w1(state))  # Ensure positive weights
        w1 = w1.view(batch_size, self.n_agents, self.embed_dim)
        
        w2 = torch.abs(self.hyper_w2(state))
        w2 = w2.view(batch_size, self.embed_dim, 1)
        
        # Generate biases
        b1 = self.hyper_b1(state)
        b1 = b1.view(batch_size, 1, self.embed_dim)
        
        b2 = self.hyper_b2(state)
        b2 = b2.view(batch_size, 1, 1)
        
        # Forward pass through mixing network
        q_values = q_values.view(batch_size, 1, self.n_agents)
        
        # First layer
        hidden = torch.bmm(q_values, w1) + b1
        hidden = torch.relu(hidden)
        
        # Second layer
        q_total = torch.bmm(hidden, w2) + b2
        q_total = q_total.view(batch_size, 1)
        
        return q_total


class QMIX:
    """
    QMIX algorithm for multi-agent traffic signal control
    """
    
    def __init__(self, obs_dims: Dict[str, int], action_dims: Dict[str, int], 
                 config: Dict = None):
        self.config = config or QMIX_CONFIG
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Agent configuration
        self.n_intersection_agents = 4  # Number of intersection agents
        self.obs_dim = obs_dims['intersections']
        self.action_dim = action_dims['intersections']
        
        # Q-networks for intersection agents
        self.q_networks = []
        self.target_q_networks = []
        
        for i in range(self.n_intersection_agents):
            q_net = QNetwork(self.obs_dim, self.action_dim).to(self.device)
            target_q_net = QNetwork(self.obs_dim, self.action_dim).to(self.device)
            
            # Initialize target network with same weights
            target_q_net.load_state_dict(q_net.state_dict())
            
            self.q_networks.append(q_net)
            self.target_q_networks.append(target_q_net)
        
        # Mixing networks
        state_dim = self.obs_dim * self.n_intersection_agents  # Global state
        self.mixing_network = MixingNetwork(
            self.n_intersection_agents, state_dim, self.config['mixing_embed_dim']
        ).to(self.device)
        
        self.target_mixing_network = MixingNetwork(
            self.n_intersection_agents, state_dim, self.config['mixing_embed_dim']
        ).to(self.device)
        
        # Initialize target mixing network
        self.target_mixing_network.load_state_dict(self.mixing_network.state_dict())
        
        # Optimizers
        q_params = []
        for q_net in self.q_networks:
            q_params.extend(list(q_net.parameters()))
        q_params.extend(list(self.mixing_network.parameters()))
        
        self.optimizer = optim.Adam(q_params, lr=self.config['learning_rate'])
        
        # Experience replay buffer
        self.replay_buffer = deque(maxlen=self.config['buffer_size'])
        
        # Exploration
        self.epsilon = self.config['epsilon_start']
        
        # Training step counter
        self.training_step = 0
        
    def get_actions(self, observations: Dict[str, np.ndarray], 
                   deterministic: bool = False) -> Dict[str, Any]:
        """Get actions for all intersection agents"""
        
        if 'intersections' not in observations:
            return {'intersections': [0] * self.n_intersection_agents}
        
        obs = torch.FloatTensor(observations['intersections']).to(self.device)
        actions = []
        
        with torch.no_grad():
            for i, q_net in enumerate(self.q_networks):
                if i < len(obs):
                    q_values = q_net(obs[i:i+1])
                    
                    if deterministic or random.random() > self.epsilon:
                        action = torch.argmax(q_values, dim=1).item()
                    else:
                        action = random.randint(0, self.action_dim - 1)
                    
                    actions.append(action)
                else:
                    actions.append(0)  # Default action
        
        return {'intersections': actions}
    
    def store_experience(self, obs: Dict, actions: Dict, rewards: Dict,
                        next_obs: Dict, dones: bool):
        """Store experience in replay buffer"""
        
        if 'intersections' not in obs:
            return
        
        # Create global state
        global_state = obs['intersections'].flatten()
        next_global_state = next_obs['intersections'].flatten()
        
        experience = {
            'obs': obs['intersections'],
            'actions': actions['intersections'],
            'reward': rewards['global'],  # Use global reward
            'next_obs': next_obs['intersections'],
            'done': dones,
            'global_state': global_state,
            'next_global_state': next_global_state
        }
        
        self.replay_buffer.append(experience)
    
    def update(self):
        """Update Q-networks and mixing network"""
        
        if len(self.replay_buffer) < self.config['batch_size']:
            return
        
        # Sample batch
        batch = random.sample(self.replay_buffer, self.config['batch_size'])
        
        # Prepare batch data
        obs_batch = torch.FloatTensor([exp['obs'] for exp in batch]).to(self.device)
        actions_batch = torch.LongTensor([exp['actions'] for exp in batch]).to(self.device)
        rewards_batch = torch.FloatTensor([exp['reward'] for exp in batch]).to(self.device)
        next_obs_batch = torch.FloatTensor([exp['next_obs'] for exp in batch]).to(self.device)
        dones_batch = torch.BoolTensor([exp['done'] for exp in batch]).to(self.device)
        global_states_batch = torch.FloatTensor([exp['global_state'] for exp in batch]).to(self.device)
        next_global_states_batch = torch.FloatTensor([exp['next_global_state'] for exp in batch]).to(self.device)
        
        batch_size = len(batch)
        
        # Get current Q-values for each agent
        current_q_values = []
        for i, q_net in enumerate(self.q_networks):
            if i < self.n_intersection_agents:
                q_vals = q_net(obs_batch[:, i, :])
                q_vals = q_vals.gather(1, actions_batch[:, i:i+1])
                current_q_values.append(q_vals)
        
        current_q_values = torch.cat(current_q_values, dim=1)  # [batch_size, n_agents]
        
        # Get target Q-values
        with torch.no_grad():
            next_q_values = []
            for i, target_q_net in enumerate(self.target_q_networks):
                if i < self.n_intersection_agents:
                    next_q_vals = target_q_net(next_obs_batch[:, i, :])
                    next_q_vals = torch.max(next_q_vals, dim=1, keepdim=True)[0]
                    next_q_values.append(next_q_vals)
            
            next_q_values = torch.cat(next_q_values, dim=1)  # [batch_size, n_agents]
            
            # Mix target Q-values
            target_q_total = self.target_mixing_network(next_q_values, next_global_states_batch)
            target_q_total = rewards_batch.unsqueeze(1) + \
                           self.config['gamma'] * target_q_total * (~dones_batch).unsqueeze(1).float()
        
        # Mix current Q-values
        current_q_total = self.mixing_network(current_q_values, global_states_batch)
        
        # Calculate loss
        loss = nn.MSELoss()(current_q_total, target_q_total)
        
        # Update networks
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.mixing_network.parameters()) + 
            [p for q_net in self.q_networks for p in q_net.parameters()],
            max_norm=10.0
        )
        self.optimizer.step()
        
        # Update target networks
        self.training_step += 1
        if self.training_step % self.config['target_update_freq'] == 0:
            self._update_target_networks()
        
        # Decay epsilon
        self.epsilon = max(
            self.config['epsilon_end'],
            self.epsilon * self.config['epsilon_decay']
        )
    
    def _update_target_networks(self):
        """Update target networks with soft update"""
        tau = self.config['tau']
        
        # Update target Q-networks
        for q_net, target_q_net in zip(self.q_networks, self.target_q_networks):
            for param, target_param in zip(q_net.parameters(), target_q_net.parameters()):
                target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
        
        # Update target mixing network
        for param, target_param in zip(self.mixing_network.parameters(), 
                                     self.target_mixing_network.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
    
    def save_models(self, filepath: str):
        """Save all models"""
        checkpoint = {
            'q_networks': [q_net.state_dict() for q_net in self.q_networks],
            'mixing_network': self.mixing_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'config': self.config
        }
        
        torch.save(checkpoint, filepath)
    
    def load_models(self, filepath: str):
        """Load all models"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        # Load Q-networks
        for i, state_dict in enumerate(checkpoint['q_networks']):
            if i < len(self.q_networks):
                self.q_networks[i].load_state_dict(state_dict)
                self.target_q_networks[i].load_state_dict(state_dict)
        
        # Load mixing network
        self.mixing_network.load_state_dict(checkpoint['mixing_network'])
        self.target_mixing_network.load_state_dict(checkpoint['mixing_network'])
        
        # Load optimizer and training state
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.training_step = checkpoint['training_step']