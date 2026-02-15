# Robotic Arm RL - TD3 Implementation

A reinforcement learning project implementing the Twin Delayed Deep Deterministic Policy Gradient (TD3) algorithm for training a robotic arm to perform manipulation tasks using the Robosuite simulation environment.

## Features

- **TD3 Algorithm**: State-of-the-art actor-critic RL algorithm for continuous control
- **Robosuite Integration**: Uses the "Door" environment with a Panda robot
- **GPU Acceleration**: CUDA support for faster training
- **TensorBoard Logging**: Real-time monitoring of training metrics
- **Flexible Modes**:
  - Training mode with automatic model checkpointing
  - Test/inference mode for evaluating trained agents
  - Optional rendering for visual debugging

## Requirements

- Python 3.9+
- CUDA-capable GPU (recommended)
- Windows OS (with minor modifications can work on Linux/macOS)

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/medboughrara/Robotic-Arm-RL---TD3-Implementation-open-door-.git
cd Robotic-Arm-RL---TD3-Implementation-open-door-
```

### 2. Create Virtual Environment

```bash
python -m venv venv
.\venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On Linux/macOS
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Important**: Due to compatibility issues with newer setuptools versions, you need to downgrade setuptools:

```bash
pip install "setuptools<70"
```

### 4. Create Required Directories

```bash
mkdir tmp\td3
mkdir logs
```

## Usage

### Training

To train the agent from scratch:

```bash
.\venv\Scripts\python main.py
```

To train with visual rendering (slower but helps with debugging):

```bash
.\venv\Scripts\python main.py --render
```

**Training Parameters:**
- Episodes: 600 (configurable in `main.py`)
- Actor learning rate: 0.001
- Critic learning rate: 0.002
- Network architecture: [256, 256]
- Batch size: 128

Models are automatically saved every 10 episodes to `tmp/td3/`.

### Testing/Evaluation

To evaluate a trained model:

```bash
.\venv\Scripts\python main.py --test --render
```

Or use the dedicated test script:

```bash
.\venv\Scripts\python test.py
```

**Note**: The test script runs 3 episodes with rendering and a slight delay for better visualization.

### Monitoring Training

Launch TensorBoard to monitor training progress:

```bash
.\venv\Scripts\tensorboard --logdir=logs --port 6006
```

Then open your browser to `http://localhost:6006`

## Project Structure

```
robotic-arm-rl/
├── main.py              # Main training/testing script
├── test.py              # Dedicated testing script
├── td3_torch.py         # TD3 agent implementation
├── networks.py          # Actor and Critic neural networks
├── buffer.py            # Replay buffer for experience storage
├── requirements.txt     # Python dependencies
├── tmp/td3/            # Model checkpoints (auto-created)
└── logs/               # TensorBoard logs (auto-created)
```

## Algorithm Details

### TD3 (Twin Delayed DDPG)

The implementation includes:
- **Twin Critics**: Two Q-networks to reduce overestimation bias
- **Delayed Policy Updates**: Actor updated less frequently than critics
- **Target Policy Smoothing**: Noise added to target actions
- **Replay Buffer**: Stores and samples past experiences

### Environment

- **Task**: Door opening with Panda robot arm
- **Controller**: JOINT_VELOCITY
- **Observation**: Robot proprioceptive state
- **Action**: Continuous joint velocities
- **Reward**: Task-based reward shaping

## Known Issues

1. **Gym Deprecation Warning**: The project uses `gym 0.23.0` which shows deprecation warnings. This is expected and doesn't affect functionality.

2. **Setuptools Version**: TensorBoard requires `setuptools<70` due to the removal of `pkg_resources` in newer versions.

3. **Rendering Backend**: On Windows, the project uses `glfw` for rendering. If you encounter rendering issues, ensure you have proper OpenGL drivers installed.

## Configuration

### Hyperparameters

You can modify the following hyperparameters in `main.py`:

```python
actor_learningrate = 0.001
critic_learningrate = 0.002
batch_size = 128
layer1_size = 256
layer2_size = 256
tau = 0.005  # Target network update rate
gamma = 0.99  # Discount factor
```

### Environment Settings

Modify the environment configuration in `suite.make()`:

```python
env = suite.make(
    "Door",
    robots="Panda",
    controller_configs=suite.load_controller_config(default_controller="JOINT_VELOCITY"),
    has_renderer=args.render,
    horizon=300,
    reward_shaping=True,
    control_freq=20,
)
```

## Troubleshooting

### Models Not Loading

If you see "Failed to load models":
- Ensure you've trained the agent first
- Check that `tmp/td3/` contains the checkpoint files
- Verify the network architecture matches between training and testing

### CUDA Out of Memory

Reduce the batch size in `main.py`:
```python
batch_size = 64  # or lower
```

### Import Errors

Ensure you're using the virtual environment:
```bash
.\venv\Scripts\activate
```

## Performance Tips

- **Use GPU**: Training on GPU is ~10x faster than CPU
- **Batch Size**: Larger batches (128-256) improve stability but require more memory
- **Warmup Period**: The agent uses random actions for the first 1000 steps to populate the replay buffer
- **Episode Length**: Adjust `n_games` based on your computational resources

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License - feel free to use this code for your own projects.

## Acknowledgments

- [Robosuite](https://robosuite.ai/) for the simulation environment
- Original TD3 paper: [Addressing Function Approximation Error in Actor-Critic Methods](https://arxiv.org/abs/1802.09477)
- PyTorch team for the deep learning framework

## Citation

If you use this code in your research, please cite:

```bibtex
@software{robotic_arm_td3,
  title={Robotic Arm RL - TD3 Implementation},
  author={medboughrara},
  year={2026},
  url={https://github.com/medboughrara/Robotic-Arm-RL-TD3-Implementation-Open_door}
}
```
