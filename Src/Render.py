import pygame
from PIL import Image

class Game:
    """Main game class"""
    
    def __init__(self, ai_controlled: bool = True):
        self.config = GameConfig()
        self.ai_controlled = ai_controlled
        
        # Initialize Pygame
        pygame.init()
        pygame.display.set_caption("Lunar Lander")
        self.screen = pygame.display.set_mode((self.config.SCREEN_WIDTH, 
                                               self.config.SCREEN_HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", int(64 / self.config.SCREEN_SCALE))
        
        # Load assets (placeholder colors if images not found)
        self.load_assets()
        
        # Game state
        self.player = Player(self.config)
        self.generation = 0
        self.victories = 0
        self.defeats = 0
        self.running = True
        
    def load_assets(self):
        """Load game assets"""
        # Ouvrir l'image
        Background_image = Image.open('Images/Background.png')

        # Récupérer largeur et hauteur
        width, height = Background_image.size

        self.background_ratio_height = height / self.config.SCREEN_HEIGHT

        self.background_size = (self.config.SCREEN_WIDTH, self.config.SCREEN_HEIGHT * self.background_ratio_height)

        self.background = pygame.transform.scale(
            pygame.image.load('Images/Background.png'),
            self.background_size
        )

        self.High_space = pygame.transform.scale(
            pygame.image.load('Images/High_space.png'),
            (self.config.SCREEN_WIDTH, self.config.SCREEN_WIDTH)
        )

        self.player_sprite = pygame.transform.scale(
            pygame.image.load('Images/Rocket.png'),
            (self.config.PLAYER_SIZE, self.config.PLAYER_SIZE)
        )
        self.player_thrust_sprite = pygame.transform.scale(
            pygame.image.load('Images/Rocket_Fire.png'),
            (self.config.PLAYER_SIZE, self.config.PLAYER_SIZE)
        )
        
    
    def create_simple_sprite(self, thrust: bool) -> pygame.Surface:
        """Create a simple triangle sprite"""
        size = self.config.PLAYER_SIZE
        sprite = pygame.Surface((size, size), pygame.SRCALPHA)
        
        # Draw triangle pointing up
        points = [(size//2, 0), (0, size), (size, size)]
        pygame.draw.polygon(sprite, (200, 200, 200), points)
        
        if thrust:
            # Draw thrust flame
            flame_points = [(size//2, size), (size//3, size + size//3), 
                          (2*size//3, size + size//3)]
            pygame.draw.polygon(sprite, (255, 100, 0), flame_points)
        
        return sprite
    
    def draw(self):
        """Render the game"""
        print(self.player.altitude)
        y = int(self.config.SCREEN_HEIGHT - self.background_size[1])
        if self.player.altitude > self.config.SCREEN_HEIGHT / 2:
            y += self.player.altitude - (self.config.SCREEN_HEIGHT / 2)
        self.screen.blit(self.background, (0, y))
        #print(int(self.background_size[1] - self.player.altitude), int(self.background_size[1]), int(self.player.altitude))
        
        # Draw ground line
        ground_y = self.config.SCREEN_HEIGHT - self.config.GROUND_LEVEL
        if self.player.altitude > self.config.SCREEN_HEIGHT / 2:
            ground_y = ground_y + (self.player.altitude - (self.config.SCREEN_HEIGHT / 2))
        pygame.draw.line(self.screen, (255, 0, 0), 
                        (0, ground_y), (self.config.SCREEN_WIDTH, ground_y), 2)
        
        # Draw player
        sprite = self.player_thrust_sprite if self.player.thrust_active else self.player_sprite
        rotated_sprite = pygame.transform.rotate(sprite, 360 - self.player.rotation)
        if self.player.altitude > self.config.SCREEN_HEIGHT / 2:
            sprite_rect = rotated_sprite.get_rect(center=(self.player.x, self.config.SCREEN_HEIGHT / 2))
        else:
            sprite_rect = rotated_sprite.get_rect(center=(self.player.x, self.player.y))
        self.screen.blit(rotated_sprite, sprite_rect)
        
        # Draw HUD
        self.draw_hud()
        
        pygame.display.flip()
    
    
    def run(self):
        """Main game loop"""
        while self.running:
            self.handle_input()
            self.player.update()
            
            # Check for landing/crash
            has_landed, is_success = self.check_collision()
            if has_landed:
                if is_success:
                    self.victories += 1
                    print(f"SUCCESS! Rotation: {self.player.rotation:.0f}°, Speed: {self.player.speed:.2f} m/s")
                else:
                    self.defeats += 1
                    print(f"CRASH! Rotation: {self.player.rotation:.0f}°, Speed: {self.player.speed:.2f} m/s")
                
                time.sleep(2)
                self.reset_game()
            
            self.draw()
            self.clock.tick(60)  # 60 FPS
        
        pygame.quit()