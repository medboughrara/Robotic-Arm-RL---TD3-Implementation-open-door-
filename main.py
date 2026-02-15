
import time
import os
import gym
import numpy as np
import argparse
from torch.utils.tensorboard import SummaryWriter
import robosuite as suite
from robosuite.wrappers import GymWrapper
from networks import CriticNetwork, ActorNetwork
from buffer import ReplayBuffer
from td3_torch import Agent

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true", help="Enable rendering")
    parser.add_argument("--test", action="store_true", help="Run in test mode (no training)")
    args = parser.parse_args()

    if not os.path.exists("tmp/td3"):
        os.makedirs("tmp/td3")
    
    env_name = "Door"

    env = suite.make(
        env_name,
        robots="Panda",
        controller_configs=suite.load_controller_config(default_controller= "JOINT_VELOCITY"),
        has_renderer=args.render,
        use_camera_obs=False,
        horizon=300,
        reward_shaping=True,
        control_freq=20,
        )

    env = GymWrapper(env)

    actor_learningrate = 0.001
    critic_learningrate = 0.002
    batch_size = 128
    layer1_size = 256
    layer2_size = 256
    
    agent = Agent(actor_learningrate=actor_learningrate, critic_learningrate=critic_learningrate,  tau=0.005,input_dims=env.observation_space.shape, env=env, 
                    n_actions=env.action_space.shape[0],layer1_size=layer1_size, layer2_size=layer2_size, batch_size=batch_size)

    writer = SummaryWriter('logs')
    n_games =1100
    best_score = 0
    episode_identifier = f"1 - actor_learning_rate = {actor_learningrate} - critic_learningrate = {critic_learningrate} layer1_size = {layer1_size} layer2_size = {layer2_size}"

    # Load models only in test mode
    if args.test:
        print("Loading trained models for testing...")
        agent.load_models()
        print("Models loaded successfully. Starting evaluation...")

    for i in range(n_games):
        observation = env.reset()
        done = False
        score = 0


        while not done:
            if args.test:
                action = agent.choose_action(observation, validation=True)
            else:
                action = agent.choose_action(observation)
            next_observation, reward, done, info = env.step(action)
            if args.render:
                env.render()
            score += reward
            if not args.test:
                agent.remember(observation, action, reward, next_observation, done)
                agent.learn()
            observation = next_observation

        writer.add_scalar(f"score - {episode_identifier}", score, global_step=i)

        if(i % 10 == 0) and not args.test:
            agent.save_models()


        print(f"Episode {i} score: {score}")
        

        



    



