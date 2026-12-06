from Src.Phys_Engine import Phys_Engine
from Src.Agents import Lander_Policy

import torch

class Env():
    def __init__(
            self,
            Train_Config
        ):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.Train_Config = Train_Config
        
        self.Phys_Engine = Phys_Engine(
            device,
            Train_Config
        )
    
        self.Lander_Policy = Lander_Policy(
            device,
            Train_Config
        )
        
        self.steps = self.Train_Config["steps"]
        self.generations = self.Train_Config["generations"]
        
    def Train(self):
    
        for gen in range(self.generations):
            self.scenarios_idx = torch.arange(self.Phys_Engine.Parallel_Scenarios, device=self.device, dtype=torch.int64)
            self.Phys_Engine.reset(self.scenarios_idx)
            
            for step in range(self.steps):
                Features = self.Phys_Engine.get_state()
                
                action = self.Lander_Policy.forward(Features)
                
                self.Phys_Engine.apply_model_action(action)
                
            masque = self.Lander_Policy.reproduct(self.Phys_Engine.score)
            self.Lander_Policy.reproduct(masque)
            
    
    def Inference(self):
        pass