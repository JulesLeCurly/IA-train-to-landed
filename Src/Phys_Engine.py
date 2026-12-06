import torch

class Phys_Engine:
    def __init__(
    self,
    device,
    Train_Config,
    ):
        self.device = torch.device(device) if isinstance(device, str) else device
        
        self.Train_Config = Train_Config
        self.mode = self.Train_Config["episode_length"]
        self.Spawn_pos = self.Train_Config["Spawn_pos"]

        # Reproductibilité
        self.seed = int(self.Train_Config["seed"])
        torch.manual_seed(self.seed)

        # Dimensions d'exécution (Validation stricte sans fallback)
        self.episode_length = int(self.Train_Config["episode_length"])
        self.Parallel_Scenarios = int(self.Train_Config["Parallel_Scenarios"])
        
        self._init_parameters()
        self._allocate_memory()

        self.scenarios_idx = torch.arange(self.Parallel_Scenarios, device=self.device, dtype=torch.int64)
        
    def _init_parameters(self):
        self.GRAVITY = self.Train_Config["GRAVITY"]  # m/s^2 per frame

        # Victory conditions
        self.MAX_LANDING_SPEED = self.Train_Config["MAX_LANDING_SPEED"]  # m/s
        self.LANDING_ANGLE_TOLERANCE = self.Train_Config["LANDING_ANGLE_TOLERANCE"]  # degrees from vertical

        self.GROUND_LEVEL = self.Train_Config["GROUND_LEVEL"]
        self.Max_rotation = self.Train_Config["Max_rotation"]
        self.Max_trust = self.Train_Config["Max_trust"]
        self.Max_width = self.Train_Config["Max_width"]
        
        self.prc_of_fuel_per_max_thrust = self.Train_Config["prc_of_fuel_per_max_thrust"]
    
    def _allocate_memory(self):
        """Alloue les tenseurs d'état vivants en 1D compact (Parallel_Scenarios,)."""
        n = self.Parallel_Scenarios
        dev = self.device

        # Progression temporelle
        self.starting_indices = torch.zeros(n, dtype=torch.int32, device=dev)
        
        self.pos_x = torch.zeros(n, dtype=torch.float32, device=dev)
        self.pos_y = torch.zeros(n, dtype=torch.float32, device=dev)
        
        self.velocity_x = torch.zeros(n, dtype=torch.float32, device=dev)
        self.velocity_y = torch.zeros(n, dtype=torch.float32, device=dev)
        
        self.rotation = torch.zeros(n, dtype=torch.float32, device=dev)
        
        self.fuel = torch.zeros(n, dtype=torch.float32, device=dev)
        
        self.alive = torch.ones(n, dtype=torch.bool, device=dev)
        self.win = torch.zeros(n, dtype=torch.bool, device=dev)
        
        self.score = torch.zeros(n, dtype=torch.float32, device=dev)
        self.G = torch.zeros(n, dtype=torch.float32, device=dev)

    def reset(self, scenarios_to_reset):
        if scenarios_to_reset is None:
            scenarios_to_reset = self.scenarios_idx
        
        idx = scenarios_to_reset
        n_reset = len(idx)
        if n_reset == 0:
                return
        
        self.pos_x[idx] = self.Spawn_pos["x"]
        self.pos_y[idx] = self.Spawn_pos["y"]
        
        set_vel_x = self.Train_Config["Max_vel_x"]
        set_vel_y = self.Train_Config["Max_vel_y"]
        
        self.velocity_x[idx] = torch.empty(n_reset, device=self.device).uniform_(-set_vel_x, set_vel_x)
        self.velocity_y[idx] = torch.empty(n_reset, device=self.device).uniform_(set_vel_y[0], set_vel_y[1])
        self.rotation[idx] = torch.empty(n_reset, device=self.device).uniform_(1, 360)
        
        self.fuel[idx] = 100.0
        
        self.alive[idx] = True
        self.win[idx] = False
        
        self.score[idx] = 0.0
        self.G[idx] = 0.0
    
    def get_state(self):
        Features = [
            self.pos_x,
            self.pos_y,
            self.velocity_x,
            self.velocity_y,
            self.rotation
        ]
        
        return torch.stack(Features, dim=1)
        

    def apply_model_action(self, action):
        """Applique l'action discrète du modèle à l'Open de la bougie courante."""
        action = action.to(dtype=torch.float32, device=self.device)
        alive = self.alive

        raw_rotation = action[:, 0] * self.Max_rotation - self.Max_rotation / 2
        raw_thrust = torch.where(action[:, 1] > 0.05, action[:, 1] * self.Max_trust, 0.0)
        
        raw_rotation = raw_rotation[alive]
        raw_thrust = raw_thrust[alive]
        
        fuel_per_thrust = self.prc_of_fuel_per_max_thrust / self.Max_trust

        raw_thrust = torch.where(
            self.fuel[alive] > 0,
            raw_thrust,
            0.0
        )
        
        if fuel_per_thrust > 0:
            fuel_cost = raw_thrust * fuel_per_thrust
            raw_thrust = torch.where(
                self.fuel[alive] - fuel_cost < 0,
                self.fuel[alive] / fuel_per_thrust,
                raw_thrust
            )
            
            self.fuel[alive] -= raw_thrust * fuel_per_thrust
            self.fuel[alive] = torch.clamp(self.fuel[alive], min=0)

        self.rotation[alive] = (self.rotation[alive] + raw_rotation) % 360
        thrust_angle_rad = torch.deg2rad(self.rotation[alive])
        
        self.delta_v_x = torch.sin(thrust_angle_rad) * raw_thrust
        self.delta_v_y = torch.cos(thrust_angle_rad) * raw_thrust - self.GRAVITY
        
        self.G.zero_()
        self.G[alive] = torch.hypot(self.delta_v_y, self.delta_v_x)
        
        self.velocity_x[alive] += self.delta_v_x
        self.velocity_y[alive] += self.delta_v_y

        # Update position
        self.pos_x[alive] += self.velocity_x[alive]
        self.pos_y[alive] += self.velocity_y[alive]
        
        self.pos_x[alive] = self.pos_x[alive] % self.Max_width

        has_touch = alive & (self.pos_y <= self.GROUND_LEVEL)

        speed = torch.hypot(self.velocity_x, self.velocity_y)
        tol = self.LANDING_ANGLE_TOLERANCE

        is_slow = speed < self.MAX_LANDING_SPEED
        is_upright = (self.rotation > 360 - tol) | (self.rotation < tol)

        self.win = torch.where(has_touch, is_slow & is_upright, self.win)
        self.win = torch.where(self.G >= 10, False, self.win)
        
        self.alive = self.alive & ~has_touch & (self.G < 10)
        
        self.score[alive] -= torch.clamp(self.G[alive] - 2, min=0) ** 2 * 0.1
        self.score[alive] -= 0.05
        
        speed_score = 1.0 / (1.0 + speed[has_touch] / self.MAX_LANDING_SPEED)
        angle_score = (1.0 + torch.cos(torch.deg2rad(self.rotation[has_touch]))) / 2.0
        win_bonus = torch.where(self.win[has_touch], 100.0 + self.fuel[has_touch] * 0.5, 0.0)

        self.score[has_touch] += 50.0 * speed_score + 50.0 * angle_score + win_bonus