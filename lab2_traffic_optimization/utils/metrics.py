"""
Metrics tracking and analysis utilities
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any
from collections import defaultdict, deque
import json


class MetricsTracker:
    """
    Track and analyze performance metrics during training and evaluation
    """
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.reset()
        
    def reset(self):
        """Reset all metrics"""
        self.episode_metrics = defaultdict(list)
        self.running_averages = defaultdict(lambda: deque(maxlen=self.window_size))
        self.best_metrics = {}
        self.episode_count = 0
        
    def update(self, episode_reward: float, env_metrics: Dict[str, float]):
        """Update metrics for current episode"""
        self.episode_count += 1
        
        # Store episode reward
        self.episode_metrics['rewards'].append(episode_reward)
        self.running_averages['rewards'].append(episode_reward)
        
        # Store environment metrics
        for key, value in env_metrics.items():
            self.episode_metrics[key].append(value)
            self.running_averages[key].append(value)
            
        # Update best metrics
        if not self.best_metrics or episode_reward > self.best_metrics.get('reward', float('-inf')):
            self.best_metrics = {
                'episode': self.episode_count,
                'reward': episode_reward,
                **env_metrics
            }
            
    def get_current_averages(self) -> Dict[str, float]:
        """Get current running averages"""
        averages = {}
        for key, values in self.running_averages.items():
            if values:
                averages[f'avg_{key}'] = np.mean(values)
                averages[f'std_{key}'] = np.std(values)
        return averages
        
    def get_episode_metrics(self) -> Dict[str, List[float]]:
        """Get all episode metrics"""
        return dict(self.episode_metrics)
        
    def get_best_metrics(self) -> Dict[str, Any]:
        """Get best performance metrics"""
        return self.best_metrics.copy()
        
    def get_summary_statistics(self) -> Dict[str, Dict[str, float]]:
        """Get comprehensive summary statistics"""
        summary = {}
        
        for key, values in self.episode_metrics.items():
            if values:
                summary[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'median': np.median(values),
                    'q25': np.percentile(values, 25),
                    'q75': np.percentile(values, 75)
                }
                
        return summary
        
    def calculate_improvement_rate(self, metric: str, window: int = 50) -> float:
        """Calculate improvement rate for a specific metric"""
        if metric not in self.episode_metrics or len(self.episode_metrics[metric]) < window * 2:
            return 0.0
            
        values = self.episode_metrics[metric]
        early_avg = np.mean(values[:window])
        recent_avg = np.mean(values[-window:])
        
        if early_avg == 0:
            return 0.0
            
        return (recent_avg - early_avg) / abs(early_avg) * 100
        
    def detect_convergence(self, metric: str = 'rewards', 
                          window: int = 50, threshold: float = 0.01) -> bool:
        """Detect if training has converged"""
        if metric not in self.episode_metrics or len(self.episode_metrics[metric]) < window:
            return False
            
        recent_values = self.episode_metrics[metric][-window:]
        coefficient_of_variation = np.std(recent_values) / abs(np.mean(recent_values))
        
        return coefficient_of_variation < threshold
        
    def export_to_csv(self, filepath: str):
        """Export metrics to CSV file"""
        df = pd.DataFrame(self.episode_metrics)
        df.index.name = 'episode'
        df.to_csv(filepath)
        
    def export_summary_to_json(self, filepath: str):
        """Export summary statistics to JSON"""
        summary = {
            'episode_count': self.episode_count,
            'best_metrics': self.best_metrics,
            'summary_statistics': self.get_summary_statistics(),
            'current_averages': self.get_current_averages()
        }
        
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)
            
    def compare_algorithms(self, other_tracker: 'MetricsTracker', 
                          metric: str = 'rewards') -> Dict[str, float]:
        """Compare performance with another metrics tracker"""
        if metric not in self.episode_metrics or metric not in other_tracker.episode_metrics:
            return {}
            
        self_values = self.episode_metrics[metric]
        other_values = other_tracker.episode_metrics[metric]
        
        # Align lengths
        min_length = min(len(self_values), len(other_values))
        self_values = self_values[:min_length]
        other_values = other_values[:min_length]
        
        comparison = {
            'self_mean': np.mean(self_values),
            'other_mean': np.mean(other_values),
            'self_std': np.std(self_values),
            'other_std': np.std(other_values),
            'improvement': (np.mean(self_values) - np.mean(other_values)) / abs(np.mean(other_values)) * 100,
            'statistical_significance': self._statistical_test(self_values, other_values)
        }
        
        return comparison
        
    def _statistical_test(self, values1: List[float], values2: List[float]) -> float:
        """Perform statistical significance test (simplified t-test)"""
        from scipy import stats
        
        try:
            t_stat, p_value = stats.ttest_ind(values1, values2)
            return p_value
        except ImportError:
            # Fallback if scipy not available
            return 0.5  # Neutral p-value
            
    def get_learning_curve_data(self, metric: str = 'rewards', 
                               smoothing_window: int = 10) -> Dict[str, List[float]]:
        """Get smoothed learning curve data"""
        if metric not in self.episode_metrics:
            return {}
            
        values = self.episode_metrics[metric]
        episodes = list(range(1, len(values) + 1))
        
        # Apply smoothing
        smoothed_values = []
        for i in range(len(values)):
            start_idx = max(0, i - smoothing_window // 2)
            end_idx = min(len(values), i + smoothing_window // 2 + 1)
            smoothed_values.append(np.mean(values[start_idx:end_idx]))
            
        return {
            'episodes': episodes,
            'raw_values': values,
            'smoothed_values': smoothed_values
        }


class PerformanceAnalyzer:
    """
    Advanced performance analysis utilities
    """
    
    @staticmethod
    def analyze_traffic_efficiency(metrics_history: Dict[str, List[float]]) -> Dict[str, float]:
        """Analyze traffic efficiency metrics"""
        analysis = {}
        
        if 'total_delay' in metrics_history and 'throughput' in metrics_history:
            delays = metrics_history['total_delay']
            throughput = metrics_history['throughput']
            
            # Calculate efficiency ratio
            efficiency_ratios = []
            for delay, tp in zip(delays, throughput):
                if delay > 0:
                    efficiency_ratios.append(tp / delay)
                else:
                    efficiency_ratios.append(tp)
                    
            analysis['avg_efficiency_ratio'] = np.mean(efficiency_ratios)
            analysis['efficiency_improvement'] = (
                np.mean(efficiency_ratios[-50:]) - np.mean(efficiency_ratios[:50])
            ) if len(efficiency_ratios) >= 100 else 0
            
        return analysis
        
    @staticmethod
    def analyze_delivery_performance(metrics_history: Dict[str, List[float]]) -> Dict[str, float]:
        """Analyze delivery performance metrics"""
        analysis = {}
        
        if 'late_deliveries' in metrics_history:
            late_deliveries = metrics_history['late_deliveries']
            
            # Calculate on-time delivery rate
            total_deliveries = [ld + 5 for ld in late_deliveries]  # Assume 5 on-time per episode
            on_time_rates = [(total - late) / total if total > 0 else 1.0 
                           for total, late in zip(total_deliveries, late_deliveries)]
            
            analysis['avg_on_time_rate'] = np.mean(on_time_rates)
            analysis['on_time_rate_improvement'] = (
                np.mean(on_time_rates[-50:]) - np.mean(on_time_rates[:50])
            ) if len(on_time_rates) >= 100 else 0
            
        return analysis
        
    @staticmethod
    def calculate_multi_objective_score(metrics: Dict[str, float], 
                                      weights: Dict[str, float] = None) -> float:
        """Calculate weighted multi-objective performance score"""
        if weights is None:
            weights = {
                'total_delay': -0.3,
                'late_deliveries': -0.3,
                'throughput': 0.2,
                'fuel_consumption': -0.2
            }
            
        score = 0
        for metric, value in metrics.items():
            if metric in weights:
                score += weights[metric] * value
                
        return score