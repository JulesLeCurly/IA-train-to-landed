import torch
import math


class Lander_Policy():
    def __init__(
        self,
        device,
        Train_Config
        ):

        self.device = device
        self.archi = Train_Config["archi"]
        self.n_layer = len(self.archi) - 1
        self.Parallel_models = Train_Config["Parallel_models"]
        self.Train_Config = Train_Config
        
        self.temperature = self.Train_Config["temperature"]
        self.mode_of_reproduction = self.Train_Config["mode_of_reproduction"]
        self.n_elit_keep = self.Train_Config["n_elit_keep"]
        
        
        # Reproductibilité
        self.seed = int(self.Train_Config["seed"]) 
        torch.manual_seed(self.seed)
        
        self.model = {}
        for i in range(self.n_layer):
            n_in = self.archi[i]
            n_out = self.archi[i + 1]
            bound = 1.0 / math.sqrt(n_in)
            
            self.model[f"w{i}"] = torch.empty(self.Parallel_models , n_in, n_out, device=self.device).uniform_(-bound, bound)
            self.model[f"b{i}"] = torch.empty(self.Parallel_models , 1, n_out, device=self.device).uniform_(-bound, bound)

    def forward(self, x):
        act = x.unsqueeze(1)
        for i in range(self.n_layer):
            act = act @ self.model[f"w{i}"]
            act += self.model[f"b{i}"]
            if i != self.n_layer - 1:
                act = torch.clamp(act, min=0)
    
        return torch.sigmoid(act.squeeze(1))
    
    def reproduct(self, scores):
        scores = scores.to(device=self.device, dtype=torch.float32)
        
        scores_norm = (scores - scores.mean()) / (scores.std() + 1e-8)
        prc_probs = torch.softmax(scores_norm / self.temperature, dim=0)
        
        n_children = self.Parallel_models - self.n_elit_keep
        elit_idx = torch.topk(scores, k=self.n_elit_keep).indices
        
        if self.mode_of_reproduction == "stochastic":
            indices = torch.multinomial(prc_probs, num_samples=n_children, replacement=True)
        
        else:
            counts = torch.floor(prc_probs * n_children).to(torch.int64)
            n_delta = n_children - counts.sum().item()
            
            top_idx = torch.topk(prc_probs, k=n_delta).indices
            counts[top_idx] += 1

            indices = torch.repeat_interleave(torch.arange(self.Parallel_models, device=self.device), counts)
        
        f_indices = torch.cat([elit_idx, indices], dim=0)
        
        for i in range(self.n_layer):
            self.model[f"w{i}"] = self.model[f"w{i}"][f_indices]
            self.model[f"b{i}"] = self.model[f"b{i}"][f_indices]
        
        masque = torch.ones(self.Parallel_models, dtype=torch.bool, device=self.device)
        masque[:self.n_elit_keep] = False
        
        return masque

    
    def mutation(self, mutate):
        n_mutate = mutate.sum().item()
        
        for i in range(self.n_layer):
            n_in = self.archi[i]
            n_out = self.archi[i + 1]
            
            self.model[f"w{i}"][mutate] += torch.normal(
                0.0,
                0.1 / math.sqrt(n_in),
                (n_mutate, n_in, n_out),
                device=self.device
            )
            
            self.model[f"b{i}"][mutate] += torch.normal(
                0.0,
                0.05 / math.sqrt(n_in),
                (n_mutate, 1, n_out),
                device=self.device
            )
    
        