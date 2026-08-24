import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
from experices import expericence
import itertools
import yaml 
import torch
import torch.nn as nn
import torch.optim as optim
import os
import argparse
import random

if torch.backends.mps.is_available():
     device = torch.device("mps")
elif torch.cuda.is_available():
     device = "cuda"
else: 
     device = "cpu"

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR,exist_ok = True)

      
class Agent:

     def __init__(self,param_set):
         self.param_set = param_set
         with open("parameter.yaml","r") as f:
             all_param = yaml.safe_load(f)
             param = all_param[param_set]

             self.alpha = param["alpha"]
             self.gamma = param["gamma"]

             self.epsilon_init = param["epsilon_init"]
             self.epsilon_min = param["epsilon_min"]
             self.epsilon_decay = param["epsilon_decay"]

             self.expericence_size = param["expericence_size"]
             self.min_batch_size = param["min_batch_size"]

             self.network_sync_rate = param["network_sync_rate"]
             self.reward_threshold = param["reward_threshold"]

             self.loss_fnn = nn.MSELoss()
             self.optimizer = None

             self.LOG_FILE = os.path.join(RUNS_DIR,f"{self.param_set}.log")
             self.MODEL_FILE = os.path.join(RUNS_DIR,f"{self.param_set}.pt")

     def run(self,training=True,render=False):
         env = gym.make("FlappyBird-v0", render_mode="human" if render else None)


         num_state = env.observation_space.shape[0]
         num_action = env.action_space.n
         policy_dqn = DQN(num_state,num_action).to(device)

         if training:
             memory = expericence(self.expericence_size)
             epsilon = self.epsilon_init
             target_dqn = DQN(num_state,num_action).to(device)
             target_dqn.load_state_dict(policy_dqn.state_dict())

             steps = 0

             self.optimizer = optim.Adam(policy_dqn.parameters(),lr = self.alpha)
             best_reward = float("-inf")

         else:
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
            policy_dqn.eval()


         for episods in itertools.count():
             state, _ = env.reset()
             state = torch.tensor(state,dtype = torch.float,device = device)
             episode_reward = 0
             terminated = False

             while (not terminated and episode_reward < self.reward_threshold):

                 if training and random.random() < epsilon:
                     action = env.action_space.sample() # explor
                     action = torch.tensor(action,dtype = torch.long,device = device)
                 else:
                     with torch.no_grad():
                         action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax() # exploit 
                         
                                   # Processing:
                 next_state, reward, terminated, _, info = env.step(action)
                 episode_reward += reward 

                 reward = torch.tensor(reward,dtype=torch.float,device = device)
                 next_state = torch.tensor(next_state,dtype=torch.float,device = device)
                         
                 if training:
                     memory.appand((state,action,next_state,reward,terminated))
                     steps += 1
                 state = next_state

                      # Checking if the player is still alive           
             if training:
                 epsilon = max(epsilon*self.epsilon_decay, self.epsilon_min)
                 print(
                      f"Episode: {episods + 1} | "
                      f"Reward: {episode_reward} | "
                      f"Epsilon: {epsilon:.4f}"
                          )

                 if episode_reward > best_reward:
                    log_msg = f"best_reward = {episode_reward} for episode = {episods + 1}"

                    with open(self.LOG_FILE,"a") as f:
                        f.write(log_msg + "\n")

                    torch.save(policy_dqn.state_dict(),self.MODEL_FILE)
                    best_reward = episode_reward

             if training and len(memory) >= self.min_batch_size:
                mini_batch = memory.sample(self.min_batch_size)  
                self.optimize(mini_batch,policy_dqn,target_dqn) 
                

                if steps >= self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())   
                    steps = 0  

     def optimize(self,mini_batch,policy_dqn,target_dqn):
        state,action,next_state,reward,termination = zip(*mini_batch)

        state = torch.stack(state)
        action = torch.stack(action)
        next_state = torch.stack(next_state)
        reward = torch.stack(reward)
        termination = torch.tensor(termination, dtype=torch.float, device=device)

        with torch.no_grad():
            target_q = reward + (1-termination) * self.gamma * target_dqn(next_state).max(dim=1)[0]

        current_q = policy_dqn(state).gather(dim=1, index=action.unsqueeze(dim = 1)).squeeze()

        loss = self.loss_fnn(current_q,target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

if __name__ ==  "__main__":
    parser = argparse.ArgumentParser(description= 'Train or test model')
    parser.add_argument('hyperparameters',help =' ')
    parser.add_argument('--train',help = 'Training mode', action = 'store_true')
    args = parser.parse_args()

    dql = Agent(param_set = args.hyperparameters)

    if args.train:
        dql.run(training = True)

    else:
        dql.run(training = False , render = True)




          
                           
            
