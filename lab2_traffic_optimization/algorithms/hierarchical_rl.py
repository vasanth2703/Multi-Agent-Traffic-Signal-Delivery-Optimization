"""
Hierarchical RL implementation for traffic optimization
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Any
from collections import deque
import random

try:
    from ..config.training_config import HIERARCHICAL_CONFIG
except ImportError:
    # Fallback for when running as script
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config.training_config import HIERARCHICAL_CONFIG


class HighLevelPolicy(nn.Module):
    """High-level policy for fleet dispatcher"""
    
    def __init__(self, obs_dim: int, goal_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.goal_dim = goal_dim
        
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, goal_dim),
            nn.Tanh()  # Goals in [-1, 1]
        )
        
    def forward(self, obs):
        return self.network(obs)


class LowLevelPolicy(nn.Module):
    """Low-level policy for intersection agents"""
    
    def __init__(self, obs_dim: int, goal_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(obs_dim + goal_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, obs, goal):
        combined_input = torch.cat([obs, goal], dim=-1)
        return self.network(combined_input)


class HierarchicalCritic(nn.Module):
    """Critic network for hierarchical RL"""
    
    def __init__(self, obs_dim: int, goal_dim: int = 0, hidden_dim: int = 128):
        super().__init__()
        
        input_dim = obs_dim + goal_dim
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, obs, goal=None):
        if goal is not None:
            combined_input = torch.cat([obs, goal], dim=-1)
        else:
            combined_input = obs
        return self.network(combined_input)


class HierarchicalRL:
    """
    Hierarchical RL for traffic optimization with high-level dispatcher and low-level signals
    """
    
    def __init__(self, obs_dims: Dict[str, int], action_dims: Dict[str, int], 
                 config: Dict = None):
        self.config = config or HIERARCHICAL_CONFIG
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Dimensions
        self.dispatcher_obs_dim = obs_dims['dispatcher']
        self.intersection_obs_dim = obs_dims['intersections']
        self.intersection_action_dim = action_dims['intersections']
        self.goal_dim = self.config['goal_embedding_dim']
        self.n_intersections = 4
        
        # High-level policy (dispatcher)
        self.high_level_policy = HighLevelPolicy(
            self.dispatcher_obs_dim, 
            self.goal_dim * self.n_intersections  # Goals for all intersections
        ).to(self.device)
        
        self.high_level_critic = HierarchicalCritic(
            self.dispatcher_obs_dim
        ).to(self.device)
        
        # Low-level policies (intersection agents)
        self.low_level_policies = []
        self.low_level_critics = []
        
        for i in range(self.n_intersections):
            policy = LowLevelPolicy(
                self.intersection_obs_dim,
                self.goal_dim,
                self.intersection_action_dim
            ).to(self.device)
            
            critic = HierarchicalCritic(
                self.intersection_obs_dim,
                self.goal_dim
            ).to(self.device)
            
            self.low_level_policies.append(policy)
            self.low_level_critics.append(critic)
        
        # Optimizers
        self.high_level_optimizer = optim.Adam(
            list(self.high_level_policy.parameters()) + 
            list(self.high_level_critic.parameters()),
            lr=self.config['high_level_lr']
        )
        
        self.low_level_optimizers = []
        for i in range(self.n_intersections):
            optimizer = optim.Adam(
                list(self.low_level_policies[i].parameters()) + 
                list(self.low_level_critics[i].parameters()),
                lr=self.config['low_level_lr']
            )
            self.low_level_optimizers.append(optimizer)
        
        # Experience buffers
        self.high_level_buffer = deque(maxlen=10000)
        self.low_level_buffers = [deque(maxlen=10000) for _ in range(self.n_intersections)]
        
        # Goal tracking
        self.current_goals = None
        self.goal_step_counter = 0
        
    def get_actions(self, observations: Dict[str, np.ndarray], 
                   deterministic: bool = False) -> Dict[str, Any]:
        """Get hierarchical actions"""
        
        actions = {}
        
        # High-level action (generate goals every K steps)
        if (self.goal_step_counter % self.config['high_level_freq'] == 0 or 
            self.current_goals is None):
            
            if 'dispatcher' in observations:
                dispatcher_obs = torch.FloatTensor(observations['dispatcher']).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    goals = self.high_level_policy(dispatcher_obs)
                    goals = goals.squeeze(0)  # Remove batch dimension
                    
                # Reshape goals for each intersection
                self.current_goals = goals.view(self.n_intersections, self.goal_dim)
            else:
                # Default goals if no dispatcher observation
                self.current_goals = torch.zeros(self.n_intersections, self.goal_dim).to(self.device)
        
        self.goal_step_counter += 1
        
        # Low-level actions (intersection agents)
        if 'intersections' in observations:
            intersection_obs = torch.FloatTensor(observations['intersections']).to(self.device)
            intersection_actions = []
            
            for i in range(min(self.n_intersections, len(intersection_obs))):
                obs = intersection_obs[i:i+1]
                goal = self.current_goals[i:i+1]
                
                with torch.no_grad():
                    action_probs = self.low_level_policies[i](obs, goal)
                    
                    if deterministic:
                        action = torch.argmax(action_probs, dim=-1).item()
                    else:
                        dist = torch.distributions.Categorical(action_probs)
                        action = dist.sample().item()
                    
                    intersection_actions.append(action)
            
            actions['intersections'] = intersection_actions
        
        # Dispatcher action (placeholder - could be route optimization trigger)
        actions['dispatcher'] = 0
        
        return actions
    
    def store_experience(self, obs: Dict, actions: Dict, rewards: Dict,
                        next_obs: Dict, dones: bool, info: Dict = None):
        """Store hierarchical experience"""
        
        # Store high-level experience (every K steps)
        if self.goal_step_counter % self.config['high_level_freq'] == 0:
            if 'dispatcher' in obs and 'dispatcher' in next_obs:
                high_level_exp = {
                    'obs': obs['dispatcher'],
                    'reward': rewards['global'],
                    'next_obs': next_obs['dispatcher'],
                    'done': dones
                }
                self.high_level_buffer.append(high_level_exp)
        
        # Store low-level experiences
        if 'intersections' in obs and 'intersections' in actions:
            for i in range(min(self.n_intersections, len(obs['intersections']))):
                
                # Calculate intrinsic reward based on goal achievement
                intrinsic_reward = self._calculate_intrinsic_reward(
                    obs['intersections'][i], 
                    next_obs['intersections'][i],
                    self.current_goals[i] if self.current_goals is not None else None
                )
                
                # Combined reward
                total_reward = (rewards['intersections'][i] + 
                              self.config['intrinsic_reward_weight'] * intrinsic_reward)
                
                low_level_exp = {
                    'obs': obs['intersections'][i],
                    'action': actions['intersections'][i],
                    'reward': total_reward,
                    'next_obs': next_obs['intersections'][i],
                    'done': dones,
                    'goal': self.current_goals[i].cpu().numpy() if self.current_goals is not None else np.zeros(self.goal_dim)
                }
                
                self.low_level_buffers[i].append(low_level_exp)
    
    def _calculate_intrinsic_reward(self, obs: np.ndarray, next_obs: np.ndarray, 
                                  goal: torch.Tensor) -> float:
        """Calculate intrinsic reward based on goal achievement"""
        
        if goal is None:
            return 0.0
        
        # Simple goal-based reward: negative distance to goal
        # In practice, this would be more sophisticated
        goal_np = goal.cpu().numpy()
        
        # Use queue lengths as state representation for goal matching
        current_queues = obs[:4]  # First 4 elements are queue lengths
        next_queues = next_obs[:4]
        
        # Goal represents desired queue length changes
        desired_change = goal_np[:4] if len(goal_np) >= 4 else np.zeros(4)
        actual_change = next_queues - current_queues
        
        # Reward based on alignment with desired change
        alignment = -np.mean((actual_change - desired_change) ** 2)
        
        return float(alignment)
    
    def update(self):
        """Update hierarchical policies"""
        
        # Update low-level policies
        for i in range(self.n_intersections):
            if len(self.low_level_buffers[i]) >= 32:
                self._update_low_level_policy(i)
        
        # Update high-level policy (less frequently)
        if len(self.high_level_buffer) >= 32:
            self._update_high_level_policy()
    
    def _update_low_level_policy(self, agent_idx: int):
        """Update low-level policy for specific agent"""
        
        buffer = self.low_level_buffers[agent_idx]
        policy = self.low_level_policies[agent_idx]
        critic = self.low_level_critics[agent_idx]
        optimizer = self.low_level_optimizers[agent_idx]
        
        # Sample batch
        batch_size = min(32, len(buffer))
        batch = random.sample(buffer, batch_size)
        
        # Prepare batch data
        obs = torch.FloatTensor([exp['obs'] for exp in batch]).to(self.device)
        actions = torch.LongTensor([exp['action'] for exp in batch]).to(self.device)
        rewards = torch.FloatTensor([exp['reward'] for exp in batch]).to(self.device)
        next_obs = torch.FloatTensor([exp['next_obs'] for exp in batch]).to(self.device)
        dones = torch.BoolTensor([exp['done'] for exp in batch]).to(self.device)
        goals = torch.FloatTensor([exp['goal'] for exp in batch]).to(self.device)
        
        # Calculate advantages
        with torch.no_grad():
            values = critic(obs, goals).squeeze()
            next_values = critic(next_obs, goals).squeeze()
            
            targets = rewards + 0.99 * next_values * (~dones).float()
            advantages = targets - values
        
        # Policy loss
        action_probs = policy(obs, goals)
        log_probs = torch.log(action_probs.gather(1, actions.unsqueeze(1))).squeeze()
        policy_loss = -(log_probs * advantages.detach()).mean()
        
        # Value loss
        current_values = critic(obs, goals).squeeze()
        value_loss = nn.MSELoss()(current_values, targets)
        
        # Total loss
        total_loss = policy_loss + 0.5 * value_loss
        
        # Update
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(policy.parameters()) + list(critic.parameters()),
            max_norm=0.5
        )
        optimizer.step()
    
    def _update_high_level_policy(self):
        """Update high-level policy"""
        
        # Sample batch
        batch_size = min(32, len(self.high_level_buffer))
        batch = random.sample(self.high_level_buffer, batch_size)
        
        # Prepare batch data
        obs = torch.FloatTensor([exp['obs'] for exp in batch]).to(self.device)
        rewards = torch.FloatTensor([exp['reward'] for exp in batch]).to(self.device)
        next_obs = torch.FloatTensor([exp['next_obs'] for exp in batch]).to(self.device)
        dones = torch.BoolTensor([exp['done'] for exp in batch]).to(self.device)
        
        # Calculate advantages
        with torch.no_grad():
            values = self.high_level_critic(obs).squeeze()
            next_values = self.high_level_critic(next_obs).squeeze()
            
            targets = rewards + 0.99 * next_values * (~dones).float()
            advantages = targets - values
        
        # Policy loss (simplified - in practice would use proper policy gradient)
        goals = self.high_level_policy(obs)
        policy_loss = -advantages.mean()  # Simplified loss
        
        # Value loss
        current_values = self.high_level_critic(obs).squeeze()
        value_loss = nn.MSELoss()(current_values, targets)
        
        # Total loss
        total_loss = policy_loss + 0.5 * value_loss
        
        # Update
        self.high_level_optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.high_level_policy.parameters()) + 
            list(self.high_level_critic.parameters()),
            max_norm=0.5
        )
        self.high_level_optimizer.step()
    
    def save_models(self, filepath: str):
        """Save all models"""
        checkpoint = {
            'high_level_policy': self.high_level_policy.state_dict(),
            'high_level_critic': self.high_level_critic.state_dict(),
            'low_level_policies': [policy.state_dict() for policy in self.low_level_policies],
            'low_level_critics': [critic.state_dict() for critic in self.low_level_critics],
            'config': self.config
        }
        
        torch.save(checkpoint, filepath)
    
    def load_models(self, filepath: str):
        """Load all models"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        # Load high-level models
        self.high_level_policy.load_state_dict(checkpoint['high_level_policy'])
        self.high_level_critic.load_state_dict(checkpoint['high_level_critic'])
        
        # Load low-level models
        for i, (policy_state, critic_state) in enumerate(
            zip(checkpoint['low_level_policies'], checkpoint['low_level_critics'])
        ):
            if i < len(self.low_level_policies):
                self.low_level_policies[i].load_state_dict(policy_state)
                self.low_level_critics[i].load_state_dict(critic_state)