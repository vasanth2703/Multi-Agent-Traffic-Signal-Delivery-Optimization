# Quick Start Guide - Lab 2 Traffic Optimization

## 🚀 Getting Started

### 1. Test Your Setup
First, verify that everything is working:

```bash
# Test imports only
python test_imports_only.py

# Test basic functionality
python run_simple_test.py
```

### 2. Install Dependencies

**Minimal setup** (for basic testing):
```bash
pip install torch numpy matplotlib
```

**Full setup** (for all features):
```bash
pip install -r requirements.txt
```

### 3. Run Training

**Quick test** (20 episodes):
```bash
python main.py --algorithm mappo --episodes 20
```

**Full training** (1000 episodes):
```bash
python main.py --algorithm mappo --episodes 1000
```

**With visualization**:
```bash
python main.py --algorithm mappo --episodes 100 --render
```

### 4. Run Experiments

```bash
python experiments/run_experiments.py --episodes 500
```

## 🔧 Troubleshooting

### Import Errors
If you get import errors, try:
1. Make sure you're in the `lab2_traffic_optimization` directory
2. Run `python test_imports_only.py` to check specific issues
3. Install missing dependencies

### Memory Issues
If you run out of memory:
1. Reduce batch size in `config/training_config.py`
2. Reduce episode length or number of episodes
3. Use CPU instead of GPU by setting `CUDA_VISIBLE_DEVICES=""`

### Performance Issues
For faster training:
1. Reduce grid size in `config/environment_config.py`
2. Reduce number of intersections or delivery vehicles
3. Use smaller neural networks

## 📊 Expected Results

After training, you should see:
- **Reward improvement**: From ~-150 to ~-85
- **Delay reduction**: 40-50% improvement
- **Delivery performance**: Better on-time rates
- **Learning curves**: Upward trending rewards

## 🎯 Key Files

- `main.py`: Main training script
- `config/`: Configuration files
- `algorithms/mappo.py`: MAPPO implementation
- `environment/`: Traffic simulation
- `experiments/`: Comparison experiments

## 📈 Next Steps

1. Try different algorithms (QMIX, Hierarchical RL)
2. Modify environment parameters
3. Add new performance metrics
4. Experiment with reward function weights

## 🆘 Need Help?

1. Check `PROJECT_OVERVIEW.md` for detailed documentation
2. Run test scripts to isolate issues
3. Review configuration files for parameter explanations
4. Check algorithm papers for theoretical background