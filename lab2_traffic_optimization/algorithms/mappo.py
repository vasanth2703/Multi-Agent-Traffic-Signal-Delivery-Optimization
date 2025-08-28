"""
Multi-Agent Proximal Policy Optimization (MAPPO) implementation
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Any
from collections import deque
import random

try:
    from ..config.training_config import MAPPO_CONFIG
except ImportError:
    # Fallback for when running as script
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config.training_config import MAPPO_CONFIG


class ActorNetwork(nn.Module):
    """Actor network for MAPPO"""
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, obs):
        return self.network(obs)
        
    def get_action(self, obs, deterministic=False):
        """Get action from observation"""
        with torch.no_grad():
            probs = self.forward(obs)
            
            if deterministic:
                action = torch.argmax(probs, dim=-1)
            else:
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()
                
            return action, torch.log(probs.gather(1, action.unsqueeze(-1)))


class CriticNetwork(nn.Module):
    """Critic network for MAPPO"""
    
    def __init__(self, obs_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, obs):
        return self.network(obs)


class MAPPO:
    """
    Multi-Agent Proximal Policy Optimization for traffic signal control
    """
    
    def __init__(self, obs_dims: Dict[str, int], action_dims: Dict[str, int], 
                 config: Dict = None):
        self.config = config or MAPPO_CONFIG
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize networks for each agent type
        self.actors = {}
        self.critics = {}
        self.optimizers = {}
        
        # Intersection agents
        if 'intersections' in obs_dims:
            self.actors['intersections'] = []
            self.critics['intersections'] = []
            self.optimizers['intersections'] = []
            
            # Import number of intersections from config
            try:
                from ..config.environment_config import NUM_INTERSECTIONS
            except ImportError:
                import sys
                import os
                sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                from config.environment_config import NUM_INTERSECTIONS
            
            n_intersections = NUM_INTERSECTIONS
            
            for i in range(n_intersections):
                actor = ActorNetwork(
                    obs_dims['intersections'], 
                    action_dims['intersections']
                ).to(self.device)
                
                critic = CriticNetwork(obs_dims['intersections']).to(self.device)
                
                self.actors['intersections'].append(actor)
                self.critics['intersections'].append(critic)
                
                # Separate optimizers for actor and critic
                actor_opt = optim.Adam(actor.parameters(), lr=self.config['learning_rate'])
                critic_opt = optim.Adam(critic.parameters(), lr=self.config['learning_rate'])
                
                self.optimizers['intersections'].append({
                    'actor': actor_opt,
                    'critic': critic_opt
                })
        
        # Dispatcher agent
        if 'dispatcher' in obs_dims:
            try:
                from ..config.environment_config import DISPATCHER_ACTION_SPACE
            except ImportError:
                import sys
                import os
                sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                from config.environment_config import DISPATCHER_ACTION_SPACE
                
            self.actors['dispatcher'] = ActorNetwork(
                obs_dims['dispatcher'],
                DISPATCHER_ACTION_SPACE
            ).to(self.device)
            
            self.critics['dispatcher'] = CriticNetwork(
                obs_dims['dispatcher']
            ).to(self.device)
            
            self.optimizers['dispatcher'] = {
                'actor': optim.Adam(
                    self.actors['dispatcher'].parameters(), 
                    lr=self.config['learning_rate']
                ),
                'critic': optim.Adam(
                    self.critics['dispatcher'].parameters(),
                    lr=self.config['learning_rate']
                )
            }
        
        # Experience buffer
        try:
            from ..config.environment_config import NUM_INTERSECTIONS
        except ImportError:
            import sys
            import os
            sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from config.environment_config import NUM_INTERSECTIONS
            
        self.buffer = {
            'intersections': [deque(maxlen=10000) for _ in range(NUM_INTERSECTIONS)],
            'dispatcher': deque(maxlen=10000)
        }
        
        # Store number of intersections for later use
        self.n_intersections = n_intersections
        
    def get_actions(self, observations: Dict[str, np.ndarray], 
                   deterministic: bool = False) -> Dict[str, Any]:
        """Get actions for all agents"""
        actions = {}
        log_probs = {}
        
        # Intersection actions
        if 'intersections' in observations:
            obs = torch.FloatTensor(observations['intersections']).to(self.device)
            intersection_actions = []
            intersection_log_probs = []
            
            for i, actor in enumerate(self.actors['intersections']):
                action, log_prob = actor.get_action(obs[i:i+1], deterministic)
                intersection_actions.append(action.item())
                intersection_log_probs.append(log_prob.item())
                
            actions['intersections'] = intersection_actions
            log_probs['intersections'] = intersection_log_probs
            
        # Dispatcher action
        if 'dispatcher' in observations:
            obs = torch.FloatTensor(observations['dispatcher']).unsqueeze(0).to(self.device)
            action, log_prob = self.actors['dispatcher'].get_action(obs, deterministic)
            actions['dispatcher'] = action.item()
            log_probs['dispatcher'] = log_prob.item()
            
        return actions, log_probs
        
    def store_experience(self, obs: Dict, actions: Dict, rewards: Dict, 
                        next_obs: Dict, dones: Dict, log_probs: Dict):
        """Store experience in replay buffer"""
        
        # Store intersection experiences
        if 'intersections' in obs:
            for i in range(len(obs['intersections'])):
                experience = {
                    'obs': obs['intersections'][i],
                    'action': actions['intersections'][i],
                    'reward': rewards['intersections'][i],
                    'next_obs': next_obs['intersections'][i],
                    'done': dones,
                    'log_prob': log_probs['intersections'][i]
                }
                self.buffer['intersections'][i].append(experience)
                
        # Store dispatcher experience
        if 'dispatcher' in obs:
            experience = {
                'obs': obs['dispatcher'],
                'action': actions['dispatcher'],
                'reward': rewards['dispatcher'],
                'next_obs': next_obs['dispatcher'],
                'done': dones,
                'log_prob': log_probs['dispatcher']
            }
            self.buffer['dispatcher'].append(experience)
            
    def update(self):
        """Update all agents using PPO"""
        
        # Update intersection agents
        if 'intersections' in self.buffer:
            for i, buffer in enumerate(self.buffer['intersections']):
                if len(buffer) >= self.config['batch_size']:
                    self._update_agent(
                        buffer, 
                        self.actors['intersections'][i],
                        self.critics['intersections'][i],
                        self.optimizers['intersections'][i]
                    )
                    
        # Update dispatcher agent
        if len(self.buffer['dispatcher']) >= self.config['batch_size']:
            self._update_agent(
                self.buffer['dispatcher'],
                self.actors['dispatcher'],
                self.critics['dispatcher'],
                self.optimizers['dispatcher']
            )
            
    def _update_agent(self, buffer: deque, actor: nn.Module, critic: nn.Module, 
                     optimizers: Dict):
        """Update individual agent using PPO"""
        
        # Sample batch
        batch = random.sample(buffer, self.config['batch_size'])
        
        # Prepare batch data
        obs = torch.FloatTensor(np.array([exp['obs'] for exp in batch])).to(self.device)
        actions = torch.LongTensor([exp['action'] for exp in batch]).to(self.device)
        
        # Handle rewards that might be dictionaries
        reward_values = []
        for exp in batch:
            if isinstance(exp['reward'], dict) and 'global' in exp['reward']:
                reward_values.append(exp['reward']['global'])
            elif isinstance(exp['reward'], (int, float)):
                reward_values.append(exp['reward'])
            else:
                # Default to 0 if reward format is unexpected
                reward_values.append(0.0)
        rewards = torch.FloatTensor(reward_values).to(self.device)
        next_obs = torch.FloatTensor(np.array([exp['next_obs'] for exp in batch])).to(self.device)
        dones = torch.FloatTensor([float(exp['done']) for exp in batch]).to(self.device)
        old_log_probs = torch.FloatTensor([exp['log_prob'] for exp in batch]).to(self.device)
        
        # Calculate advantages using GAE
        with torch.no_grad():
            values = critic(obs).squeeze()
            next_values = critic(next_obs).squeeze()
            
            advantages = self._calculate_gae(rewards, values, next_values, dones)
            returns = advantages + values
            
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update
        for _ in range(self.config['n_epochs']):
            # Actor update
            probs = actor(obs)
            dist = torch.distributions.Categorical(probs)
            new_log_probs = dist.log_prob(actions)
            
            ratio = torch.exp(new_log_probs - old_log_probs)
            
            surr1 = ratio * advantages
            surr2 = torch.clamp(
                ratio, 
                1 - self.config['clip_range'],
                1 + self.config['clip_range']
            ) * advantages
            
            actor_loss = -torch.min(surr1, surr2).mean()
            entropy_loss = -dist.entropy().mean()
            
            total_actor_loss = (
                actor_loss + 
                self.config['ent_coef'] * entropy_loss
            )
            
            optimizers['actor'].zero_grad()
            total_actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                actor.parameters(), 
                self.config['max_grad_norm']
            )
            optimizers['actor'].step()
            
            # Critic update
            current_values = critic(obs).squeeze()
            critic_loss = nn.MSELoss()(current_values, returns)
            
            optimizers['critic'].zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                critic.parameters(),
                self.config['max_grad_norm']
            )
            optimizers['critic'].step()
            
    def _calculate_gae(self, rewards: torch.Tensor, values: torch.Tensor,
                      next_values: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        """Calculate Generalized Advantage Estimation"""
        advantages = torch.zeros_like(rewards)
        gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = next_values[t] * (1.0 - dones[t])
            else:
                next_value = values[t + 1]
                
            delta = rewards[t] + self.config['gamma'] * next_value - values[t]
            gae = delta + self.config['gamma'] * self.config['gae_lambda'] * gae * (1.0 - dones[t])
            advantages[t] = gae
            
        return advantages
        
    def save_models(self, filepath: str):
        """Save all models"""
        checkpoint = {
            'actors': {},
            'critics': {},
            'config': self.config
        }
        
        # Save intersection models
        if 'intersections' in self.actors:
            checkpoint['actors']['intersections'] = [
                actor.state_dict() for actor in self.actors['intersections']
            ]
            checkpoint['critics']['intersections'] = [
                critic.state_dict() for critic in self.critics['intersections']
            ]
            
        # Save dispatcher models
        if 'dispatcher' in self.actors:
            checkpoint['actors']['dispatcher'] = self.actors['dispatcher'].state_dict()
            checkpoint['critics']['dispatcher'] = self.critics['dispatcher'].state_dict()
            
        torch.save(checkpoint, filepath)
        
    def load_models(self, filepath: str):
        """Load all models"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        # Load intersection models
        if 'intersections' in checkpoint['actors']:
            for i, state_dict in enumerate(checkpoint['actors']['intersections']):
                self.actors['intersections'][i].load_state_dict(state_dict)
                
            for i, state_dict in enumerate(checkpoint['critics']['intersections']):
                self.critics['intersections'][i].load_state_dict(state_dict)
                
        # Load dispatcher models
        if 'dispatcher' in checkpoint['actors']:
            self.actors['dispatcher'].load_state_dict(checkpoint['actors']['dispatcher'])
            self.critics['dispatcher'].load_state_dict(checkpoint['critics']['dispatcher'])