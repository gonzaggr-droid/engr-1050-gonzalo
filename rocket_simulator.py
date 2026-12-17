import numpy as np

class RocketEnv:

    def __init__(self):

        self.gravity = 144
        self.max_thrust = 360
        self.dt = 1 / 60

        self.drag_x = 0.1
        self.drag_y = 0.1

        self.successful_angle = 10
        self.successful_vy = 40
        self.successful_vx = 40
        self.successful_x = 70

        self.attempts = 0

        self.current_cost = 0
        self.current_reward = 0

        self.rng = np.random.default_rng()

        self.target_x = screen_x / 2
        self.target_y = 210

        self.reset()

    def reset(self):

        self.y = self.rng.uniform(screen_y/2 + 150, screen_y/2 + 200)
        self.vy = 0
        self.acceleration_y = 0
        
        self.x = self.rng.uniform(screen_x/2 - 300, screen_x/2 + 300)
        self.vx = 0
        self.acceleration_x = 0

        low = -np.pi/8.
        high = np.pi/8.

        self.angle = self.rng.uniform(low, high)
        self.omega = 0

        self.flying = True
        self.landed = False
        self.crashed = False

        self.previous_cost = self.cost()
        self.current_reward = 0
        self.episode_reward = 0



        return np.array([self.y, self.vy, self.x, self.vx, self.angle])

    def step(self, throttle, steering):

        self.acceleration_y = (
            self.max_thrust * throttle * np.cos(self.angle)
            - self.gravity
            - self.drag_y * self.vy
        )

        self.acceleration_x = (
            self.max_thrust * throttle * np.sin(self.angle)
            - self.drag_x * self.vx
        )

        alpha = 8*steering - 3 * self.omega
        self.omega += alpha * self.dt
        self.angle += self.omega * self.dt

        self.vy += self.acceleration_y * self.dt
        self.y += self.vy * self.dt

        self.vx += self.acceleration_x * self.dt
        self.x += self.vx * self.dt

        return np.array([self.y, self.vy])

    def successful_landing(self):

        self.success = (self.successful_angle >= abs(np.degrees(self.angle)) 
                   and self.successful_vx >= abs(self.vx) 
                   and self.successful_vy >= abs(self.vy) 
                   and self.successful_x >= abs(self.x - screen_x/2))

        if self.success:

            self.flying = False
            self.landed = True
            self.crashed = False

        else:

            self.flying = False
            self.landed = False
            self.crashed = True

        return self.success

    def cost(self):

        self.cost_weights = np.array([40/500, 50/400, 20/200, 20/np.pi])

        cost_variables = np.array([abs(self.target_x - self.x), abs(self.target_y - self.y), np.sqrt(self.vx ** 2 + self.vy ** 2), abs(self.angle)])

        cost = cost_variables.T @ self.cost_weights

        self.current_cost = cost

        return cost

    def reward(self):

        current_cost = self.cost()

        self.current_reward = self.previous_cost - current_cost

        self.current_reward -= 0.5 * self.dt

        if self.landed:

            self.current_reward += 100

        elif self.crashed:

            self.current_reward -= 100

        self.previous_cost = self.current_cost

        self.episode_reward += self.current_reward

        return self.current_reward

    def AI_reward(self, elapsed_time):

        reward = -self.cost()

        reward -= 0.5 * elapsed_time

        if self.landed:
            reward += 100
        else:
            reward -= 100

        self.episode_reward = reward

        return float(reward)

    def get_state(self):

        state = torch.tensor([
            (self.x - 500) / 500,
            (self.y - 210) / 400,

            self.vx / 200,
            self.vy / 200,

            np.sin(self.angle),
            np.cos(self.angle),

            self.omega / 3

        ], dtype=torch.float32)

        return state












class Rocket_draw:

    def __init__(self, body_color, body_width, body_height, top_color, top_height, fin_color, flame_max_length, flame_primary_color, flame_secondary_color):

        self.body_color = body_color
        self.bw = body_width
        self.bh = body_height

        self.th = top_height
        self.top_color = top_color

        self.fin_color = fin_color

        self.flame_max_length = flame_max_length
        self.flame_primary_color = flame_primary_color
        self.flame_secondary_color = flame_secondary_color

        self.surface_width = int(2 * self.bw + 2)
        self.surface_height = int(self.bh + 2 * self.th + 22)

        self.surface = pygame.Surface(
            (self.surface_width, self.surface_height),
            pygame.SRCALPHA
        )

        self.cx = self.surface_width / 2
        self.cy = self.surface_height / 2
       



    def create(self):

        pygame.draw.rect(self.surface, self.body_color, 
                         (self.cx-self.bw/2, 
                          self.cy-self.bh/2, 
                          self.bw, 
                          self.bh
                          )
                          )

        pygame.draw.polygon(self.surface, self.top_color, 
                            ((self.cx-self.bw/2, self.cy-self.bh/2), 
                             (self.cx+self.bw/2, self.cy-self.bh/2),
                             (self.cx, self.cy-self.bh/2-self.th)
                             )
                             )

        pygame.draw.polygon(self.surface, self.fin_color, 
                            ((self.cx+self.bw/2, self.cy),
                             (self.cx+self.bw, self.cy+2*self.bh/5),
                             (self.cx+self.bw, self.cy+self.bh/2),
                             (self.cx+self.bw/2, self.cy+4*self.bh/10)
                            )
                            )

        pygame.draw.polygon(self.surface, self.fin_color, 
                            ((self.cx-self.bw/2, self.cy),
                                (self.cx-self.bw, self.cy+2*self.bh/5),
                                (self.cx-self.bw, self.cy+self.bh/2),
                                (self.cx-self.bw/2, self.cy+4*self.bh/10)
                            )
                            )


        

    def update_geometry(self, position, throttle):

        image = self.surface.copy()

        if throttle > 0:

            pygame.draw.polygon(image, self.flame_primary_color,
                                ((self.cx-3*self.bw/8, self.cy+self.bh/2),
                                (self.cx, self.cy+self.bh/2+throttle*self.flame_max_length),
                                (self.cx+3*self.bw/8, self.cy+self.bh/2)
                                )
                                )

            pygame.draw.polygon(image, self.flame_secondary_color,
                                ((self.cx-1.5*self.bw/8, self.cy+self.bh/2),
                                (self.cx, self.cy+self.bh/2+1.5*throttle*self.flame_max_length/3),
                                (self.cx+1.5*self.bw/8, self.cy+self.bh/2)
                                )
                                )

        
        angle = -np.degrees(position[2])
        
        self.rotated_surface = pygame.transform.rotate(image, angle)

        self.rocket_rect = self.rotated_surface.get_rect(
            center=(position[0], screen.get_height() - position[1])
        )

        self.solid_surface = pygame.transform.rotate(
            self.surface, angle
        )

        self.mask = pygame.mask.from_surface(
            self.solid_surface
        )

        self.solid_rect = self.solid_surface.get_bounding_rect()

        self.solid_rect.move_ip(
            self.rocket_rect.x,
            self.rocket_rect.y
        )

    def draw(self):

        screen.blit(self.rotated_surface, self.rocket_rect)

    def check_collision(self):

        platform_offset = (
            background.platform_rect.x - self.rocket_rect.x,
            background.platform_rect.y - self.rocket_rect.y
            )

        ground_offset = (
            background.ground_rect.x - self.rocket_rect.x,
            background.ground_rect.y - self.rocket_rect.y
        )

        platform_collision = self.mask.overlap(
            background.platform_mask,
            platform_offset
        ) is not None

        ground_collision = self.mask.overlap(
            background.ground_mask,
            ground_offset
        ) is not None

        return (platform_collision, ground_collision)

    def check_boundaries(self):

        return not screen.get_rect().contains(self.solid_rect)









class Controls:

    def __init__(self):

        self.initial_throttle = 0
        self.minimum_throttle = 0
        self.max_throttle = 1
        self.throttle_rate = 1

        self.throttle = self.initial_throttle


        self.initial_steering = 0
        self.max_steering = 1

        self.steering = self.initial_steering


    def update(self, keyUp, keyDown, keyLeft, keyRight, dt):

        if keyUp:

            self.throttle += self.throttle_rate * dt

        if keyDown:
        
            self.throttle -= self.throttle_rate * dt

        if self.throttle > self.max_throttle:

            self.throttle = self.max_throttle

        elif self.throttle < self.minimum_throttle:

            self.throttle = self.minimum_throttle

        if keyLeft:

            self.steering = - self.max_steering

        if keyRight:
        
            self.steering = self.max_steering

        if not keyLeft and not keyRight:

            self.steering = 0

    def reset(self):

        self.throttle = self.initial_throttle
        self.steering = self.initial_steering







class Background():

    def __init__(self):

        self.platform_rect = pygame.Rect(screen_x/2 - 70, screen_y - 160, 140, 40)
        self.ground_rect = pygame.Rect(0, screen_y - 120, screen_x, 120)

        self.platform_mask = pygame.Mask(self.platform_rect.size, fill=True)
        self.ground_mask = pygame.Mask(self.ground_rect.size, fill=True)

        self.gauge_font = pygame.font.SysFont("menlo", 18, bold=True)
        self.gauge_label_font = pygame.font.SysFont("dinalternate", 11, bold=True)

        self.horizon_radius = 70

        self.horizon_surface = self.create_horizon(self.horizon_radius)
        self.horizon_mask = self.create_horizon_mask(self.horizon_radius)

    def draw_throttle(self):

        x = screen_x - 65
        y = 250

        width = 25
        height = 200

        throttle = controls.throttle

        pygame.draw.rect(screen, (35, 50, 65), (x, y, width, height), border_radius=4)

        filled_height = int(height * throttle)

        if filled_height > 0:

            pygame.draw.rect(screen, rocket.flame_primary_color, (x, y + height - filled_height, width, filled_height), border_radius=3)

        hover = env.gravity / env.max_thrust
        hover_y = y + height * (1 - hover)

        pygame.draw.line(screen, (230, 240, 250), (x-5, hover_y), (x + width + 5, hover_y), 2)

        text = self.gauge_font.render(f"{throttle * 100:.0f}%", True, (230, 240, 250))

        screen.blit(text, text.get_rect(center=(x + width / 2, y + height + 20)))

        text2 = self.gauge_font.render("Hover", True, (230, 240, 250))
        
        screen.blit(text2, text.get_rect(center=(x + width / 2 - 80, y + height - 80)))

        text3 = self.gauge_font.render("THROTTLE", True, (230, 240, 250))
                
        screen.blit(text3, text.get_rect(center=(x + width / 2 - 40, y + height - 220)))

    def draw_gauge(self, center, radius, value, minimum, maximum, min_color, max_color, positive_color, negative_color, label, unit, acceptable_range):

        cx, cy = center

        rect = pygame.Rect(cx - radius, cy - radius, radius * 2, radius * 2)
        inner_rect = pygame.Rect(cx - 3/4 * radius, cy - 3/4 * radius, radius * 3/2, radius * 3/2)

        background_color = (41, 60, 80)
        text_color = (230, 240, 250)
    
        start_angle = np.radians(-45)
        end_angle = np.radians(225)

        ratio = (value - minimum) / (maximum - minimum)
        ratio = np.clip(ratio, 0, 1)

        value_angle = end_angle - ratio * np.radians(270)

        pygame.draw.arc(screen, background_color, rect, start_angle, end_angle, 7)

        zero_ratio = -minimum / (maximum - minimum)
        zero_angle = end_angle - zero_ratio * np.radians(270)
        reference_angle = zero_angle

        if min_color <= value <= max_color:

            color = positive_color

        else:

            color = negative_color

        if abs(value_angle - reference_angle) > 0.00001:

            pygame.draw.arc(screen, color, rect, min(value_angle, reference_angle), max(value_angle, reference_angle), 7)

        min_acceptable_angle = end_angle - (min_color - minimum) / (maximum - minimum) * np.radians(270)
        max_acceptable_angle = end_angle - (max_color - minimum) / (maximum - minimum) * np.radians(270)

        if acceptable_range:

            pygame.draw.arc(screen, positive_color, inner_rect, max_acceptable_angle, min_acceptable_angle, 4 )

        number = self.gauge_font.render(f"{value:.1f}", True, text_color)

        screen.blit(number, number.get_rect(center=(cx, cy - 5)))

        unit_text = self.gauge_label_font.render(unit, True, text_color)

        screen.blit(unit_text, unit_text.get_rect(center=(cx, cy + 14)))

        label_text = self.gauge_label_font.render(label, True, text_color)

        screen.blit(label_text, label_text.get_rect(center=(cx, cy + 35)))

    def draw_gauges(self):

        gauges = [
            (env.x - screen_x/2, -screen_x/2, screen_x/2, - env.successful_x, env.successful_x, (40, 255, 160), (251, 146, 60), "X POSITION", "px", True),
            (env.y - env.target_y, -screen_y/2, screen_y/2, - 10, 10, (40, 255, 160), (251, 146, 60), "Y POSITION", "px", True),

            (env.vx, -200, 200, -env.successful_vx, env.successful_vx, (40, 255, 160), (251, 146, 60), "VX", "px/s", True),
            (env.vy, -200, 200, -env.successful_vy, env.successful_vy, (40, 255, 160), (251, 146, 60), "VY", "px/s", True),

            (env.acceleration_x, -400, 400, 0, 400, (96, 165, 250), (96, 165, 250), "AX", "px/s²", False),
            (env.acceleration_y, -400, 400, 0, 400, (96, 165, 250), (96, 165, 250), "AY", "px/s²", False)
        ]

        spacing = screen_x / len(gauges)

        radius = 47

        for i, gauge in enumerate(gauges):

            value, minimum, maximum, min_color, max_color, positive_color, negative_color, label, unit, acceptable_range = gauge

            cx = int(spacing * (i + 0.5))
            cy = screen_y - 60

            panel = pygame.Rect(cx - 65, cy - 54, 130, 108)

            pygame.draw.rect(screen, (15, 25, 38), panel, border_radius=8)

            self.draw_gauge((cx, cy), radius, value, minimum, maximum, min_color, max_color, positive_color, negative_color, label, unit, acceptable_range)

    def create_horizon(self, radius):

        size = radius * 4
        center = size // 2

        horizon = pygame.Surface((size, size), pygame.SRCALPHA)

        sky_color = (36, 94, 133)
        ground_color = (133, 92, 60)

        pygame.draw.rect(horizon, sky_color, (0, 0, size, center))

        pygame.draw.rect(horizon, ground_color, (0, center, size, center))

        pygame.draw.line(horizon, (240, 240, 240), (0, center), (size, center), 3)

        for i in [-2, -1, 1, 2]:

            y = center + i * radius / 3

            pygame.draw.line(horizon, (240, 240, 240), (center - radius * 0.3, y), (center + radius * 0.3, y), 2)

        return horizon

    def create_horizon_mask(self, radius):

        diameter = radius * 2

        mask = pygame.Surface((diameter, diameter), pygame.SRCALPHA)

        pygame.draw.circle(mask, (255, 255, 255, 255), (radius, radius), radius)

        return mask

    def draw_artificial_horizon(self, center):

        cx, cy = center

        radius = self.horizon_radius
        diameter = radius * 2

        angle = np.degrees(env.angle)

        angle = (angle + 180) % 360 - 180

        rotated = pygame.transform.rotate(self.horizon_surface, angle)

        instrument = pygame.Surface((diameter, diameter), pygame.SRCALPHA)

        rotated_rect = rotated.get_rect(center=(radius, radius))

        instrument.blit(rotated, rotated_rect)

        instrument.blit(self.horizon_mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)

        pygame.draw.arc(instrument, (40, 255, 160), (cx - radius, cy - radius, diameter, diameter), np.radians(- env.successful_angle), np.radians(env.successful_angle), 10)

        screen.blit(instrument, (cx - radius, cy - radius))

        pygame.draw.circle(screen, (100, 120, 140), center, radius, 4)

        pygame.draw.lines(screen, (250, 204, 21), False, [
                        (cx - radius * 0.8, cy),
                        (cx - radius * 0.28, cy),
                        (cx, cy + radius * 0.17),
                        (cx + radius * 0.28, cy),
                        (cx + radius * 0.8, cy)
        ], 4)

        if abs(angle) <= env.successful_angle:

            color = (94, 234, 212)

        else:

            color = (251, 146, 60)

        text = self.gauge_font.render(f"{angle:.1f}°", True, color)

        screen.blit(text, text.get_rect(center=(cx, cy + radius + 17)))
               
    def draw(self, check_collision, check_boundaries):
        
        if check_collision[0]:

            platform_color = (255, 0, 0)

        else:

            platform_color = (56, 221, 245)

        if check_collision[1]:
        
            ground_color = (255, 0, 0)
        
        else:

            ground_color = (15, 25, 38)

        if check_boundaries:

            screen_color = (255, 200, 200)

            screen.fill(screen_color)

        else:

            screen_color = (8, 14, 28)

            screen.fill(screen_color)

            rng = np.random.default_rng(42)

            for i in range(250):

                x = int(rng.uniform(0, screen_x))
                y = int(rng.uniform(0, screen_y - 120))

                brightness = int(rng.uniform(70, 220))

                pygame.draw.circle(screen, (brightness, brightness, brightness), (x, y), 1)

        pygame.draw.rect(screen, ground_color, (0, screen_y - 120, screen_x, 120))
        pygame.draw.rect(screen, (130, 152, 174), (screen_x/2 - 70, screen_y - 155, 140, 35))
        pygame.draw.rect(screen, platform_color, (screen_x/2 - 70, screen_y - 160, 140, 5))

        self.draw_throttle()
    
        """text1 = font.render(
            f"Position: ({env.x:.2f}, {env.y:.2f})",
            True, (0, 0, 0)
        )
    
        text2 = font.render(
            f"Velocity: ({env.vx:.2f}, {env.vy:.2f})",
            True, (0, 0, 0)
        )
    
        text3 = font.render(
            f"Throttle: {controls.throttle * 100:.1f}%",
            True, (0, 0, 0)
        )
    
        text4 = font.render(
            f"Angle: {np.degrees(env.angle)%360:.1f}°",
            True, (0, 0, 0)
        )
    
        text5 = font.render(
            f"FPS: {clock.get_fps():.1f}",
            True, (0, 0, 0)
        )

        text6 = font.render(
            f"Number of attempts: {env.attempts}",
            True, (0, 0, 0)
        )

        text7 = font.render(
            f"Cost: {env.current_cost}",
            True, (0, 0, 0)
        )

        text8 = font.render(
            f"Reward: {env.episode_reward:.1f}",
            True, (0, 0, 0)
        )
    
        screen.blit(text1, (20, 20))
        screen.blit(text2, (20, 40))
        screen.blit(text3, (20, 60))
        screen.blit(text4, (20, 80))
        screen.blit(text5, (20, 100))
        screen.blit(text6, (20, 120))
        screen.blit(text7, (20, 140))
        screen.blit(text8, (20, 160))"""

    def success(self):

        cx = screen_x // 2
        cy = screen_y // 2

        pygame.draw.rect(screen, (56, 221, 245), (screen_x/2 - 70, screen_y - 160, 140, 5))

        panel = pygame.Rect(cx - 200, cy - 100, 400, 200)

        pygame.draw.rect(screen, (17, 29, 45), panel, border_radius=10)

        pygame.draw.rect(screen, (41, 60, 80), panel, 2, border_radius=10)

        lines = [
            "LANDING SUCCESSFUL",
            f"VX: {env.vx:.2f} px/s",
            f"VY: {env.vy:.2f} px/s",
            f"Attitude: {np.degrees(env.angle):.2f}°",
            f"Reward: {env.episode_reward:.2f}"
        ]

        for i, line in enumerate(lines):

            color = (40, 255, 160) if i == 0 else (230, 240, 250)

            text = self.gauge_font.render(line, True, color)

            screen.blit(text, text.get_rect(center=(cx, cy - 60 + i * 30)))






class AI_model():

    def __init__(self):

        self.W1 = (torch.randn(7, 64) / np.sqrt(7)).requires_grad_()
        self.b1 = torch.zeros(64, requires_grad=True)

        self.W2 = (torch.randn(64, 64) / np.sqrt(64)).requires_grad_()
        self.b2 = torch.zeros(64, requires_grad=True)

        self.W3 = (torch.randn(64, 2) * 0.01).requires_grad_()
        self.b3 = torch.tensor([-0.4054651, 0.0], requires_grad=True)

        self.sigma = 0.5 # (exploration standard deviation)

        self.learning_rate = 0.001

    def parameters(self):

        return [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    def forward(self, state):

        h1 = torch.tanh(state @ self.W1 + self.b1)
        h2 = torch.tanh(h1 @ self.W2 + self.b2)
        output = h2 @ self.W3 + self.b3

        return output

    def select_action(self, state):

        mean = self.forward(state)

        distribution = torch.distributions.Normal(mean, self.sigma)

        action = distribution.sample()

        log_probability = distribution.log_prob(action).sum()

        throttle = torch.sigmoid(action[0])

        steering = torch.tanh(action[1])

        return throttle.item(), steering.item(), log_probability

    def run_episode(self):

        env.reset()

        env.dt = 1 / 60

        log_probabilities = []

        max_steps = 1200

        action_repeat = 4

        rocket.update_geometry((env.x, env.y, env.angle), 0)

        for step in range(max_steps):

            if step % action_repeat == 0:

                state = env.get_state()

                throttle, steering, log_prob = self.select_action(state)

                log_probabilities.append(log_prob)

            env.step(throttle, steering)

            rocket.update_geometry((env.x, env.y, env.angle), throttle)

            platform, ground = rocket.check_collision()

            boundaries = rocket.check_boundaries()

            if platform or ground or boundaries:

                env.landed = env.successful_landing()

                break

        env.flying = False

        env.crashed = not env.landed

        elapsed_time = (step + 1) * env.dt

        return env.AI_reward(elapsed_time), log_probabilities, env.landed

    def train(self):

        number_of_batches = 1000
        batch_size = 16

        baseline = -100

        reward_history = []
        success_history = []

        for batch in range(number_of_batches):

            scores = []
            successes = 0

            for episode in range(batch_size):

                reward, log_probabilities, landed = self.run_episode()

                scores.append(reward)

                if landed:

                    successes += 1

                advantage = (reward - baseline) / 100

                total_log_probability = torch.stack(log_probabilities).sum()

                loss = -advantage * total_log_probability / batch_size

                loss.backward()

            with torch.no_grad():

                for parameter in self.parameters():

                    parameter -= self.learning_rate * parameter.grad

                    parameter.grad = None

            average_reward = np.mean(scores)

            success_rate = successes / batch_size

            baseline = 0.9 * baseline + 0.1 * average_reward

            reward_history.append(average_reward)

            success_history.append(success_rate)

            self.learning_rate = max(0.0001, self.learning_rate * 0.99999)
            
            print(f"Batch: {batch + 1}")
            print(f"Reward: {average_reward:.2f}")
            print(f"Success: {success_rate * 100:.1f}")

        return reward_history, success_history

    def predict(self, state):

        with torch.no_grad():

            output = self.forward(state)

            throttle = torch.sigmoid(output[0])

            steering = torch.tanh(output[1])

        return throttle.item(), steering.item()

    def save(self, filename):

        torch.save(
            [p.detach().clone() for p in self.parameters()],
            filename
        )


    def load(self, filename):

        saved_parameters = torch.load(
            filename,
            map_location="cpu",
            weights_only=True
        )

        with torch.no_grad():

            for parameter, saved in zip(
                self.parameters(),
                saved_parameters
            ):

                parameter.copy_(saved)
















playing = True
AI_training = False
AI_trained = False

import torch
import matplotlib.pyplot as plt

import pygame
pygame.init()
pygame.font.init()

font = pygame.font.SysFont("Arial", 10)

screen_x = 1000
screen_y = 800

# Set up the drawing window
screen = pygame.display.set_mode([screen_x, screen_y])

env = RocketEnv()

env.reset()

controls = Controls()
rocket = Rocket_draw((220, 220, 255), 30, 100, (255, 0, 0), 40, (255, 0, 0), 40, (255, 120, 0), (255, 220, 0))
rocket.create()

background = Background()

clock = pygame.time.Clock()
FPS = 60

finished = False

model = AI_model()

if playing:

    running = True
    while running:

        env.dt = min(clock.tick(FPS) / 1000, 0.05)

        # Did the user click the window close button?
        for event in pygame.event.get():
            
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE: 
                    running = False

                if event.key == pygame.K_r:
                    env.reset()
                    controls.reset()
                    env.attempts += 1
                    finished = False

        if not running:
            break

        keys = pygame.key.get_pressed()

        if not finished:

            controls.update(keys[pygame.K_UP],keys[pygame.K_DOWN],keys[pygame.K_LEFT],keys[pygame.K_RIGHT],env.dt)
            env.step(controls.throttle, controls.steering)

        rocket.update_geometry((env.x, env.y, env.angle), controls.throttle)

        collision = rocket.check_collision()
        boundaries = rocket.check_boundaries()

        background.draw(collision, boundaries)

        if any(collision) or boundaries:
            
            if not boundaries and env.successful_landing():
                        background.success()

            if not finished:
                env.reward()
            
            finished = True
            controls.throttle = 0
            controls.steering = 0

            

        if not finished:
            env.reward()

        rocket.draw()

        background.draw_gauges()

        background.draw_artificial_horizon((110, 220))

        pygame.display.flip()



    # Done! Time to quit.
    pygame.quit()

elif AI_training:

    reward_history, success_history = model.train()

    model.save("rocket_trained.pth")

    plt.plot(reward_history)

    plt.xlabel("Training batch")
    plt.ylabel("Average reward")
    plt.title("Rocket AI Training")

    plt.grid()

    plt.show()


    plt.plot(np.array(success_history) * 100)

    plt.xlabel("Training batch")
    plt.ylabel("Successful landings (%)")
    plt.title("Landing Success Rate")

    plt.grid()

    plt.show()


elif AI_trained:

    model.load("rocket_trained.pth")

    running = True
    while running:

        env.dt = min(clock.tick(FPS) / 1000, 0.05)

        # Did the user click the window close button?
        for event in pygame.event.get():
            
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE: 
                    running = False

                if event.key == pygame.K_r:
                    env.reset()
                    controls.reset()
                    env.attempts += 1
                    finished = False

        if not running:
            break

        if not finished:

            throttle, steering = model.predict(env.get_state())

            controls.throttle = throttle
            controls.steering = steering
            
            env.step(throttle, steering)

        rocket.update_geometry((env.x, env.y, env.angle), throttle)

        collision = rocket.check_collision()
        boundaries = rocket.check_boundaries()

        background.draw(collision, boundaries)

        if any(collision) or boundaries:
            
            if not boundaries and env.successful_landing():
                        background.success()

            if not finished:
                env.reward()
            
            finished = True

        if not finished:
            env.reward()

        rocket.draw()

        background.draw_gauges()

        background.draw_artificial_horizon((110, 220))

        pygame.display.flip()









