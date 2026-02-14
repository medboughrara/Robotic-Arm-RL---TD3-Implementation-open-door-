import sys
print(f"Executable: {sys.executable}")
print(f"Path: {sys.path}")
try:
    import gym
    print(f"Gym version: {gym.__version__}")
    print(f"Gym file: {gym.__file__}")
except ImportError as e:
    print(f"Gym import failed: {e}")

try:
    import torch
    print(f"Torch version: {torch.__version__}")
    print(f"Torch file: {torch.__file__}")
except ImportError as e:
    print(f"Torch import failed: {e}")
