import pygame
import sys
import math
import heapq
import random

pygame.init()

# ------------------------------------------------------------
# WINDOW / GRID SETTINGS
# ------------------------------------------------------------
WIDTH, HEIGHT = 1000, 700
GRID_SIZE = 20  # each cell is 20x20 pixels
COLS = WIDTH // GRID_SIZE
ROWS = HEIGHT // GRID_SIZE
MENU_HEIGHT = 30  # top area for menu

window = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Multi-Stage Service & Dynamic Patrol Simulation")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 16)

# Global throughput counter (finished products from col2)
throughput = 0

# Global list for dynamic obstacles
dynamic_obstacles = []  # List of DynamicObstacle objects

# ------------------------------------------------------------
# 8-DIRECTION A* PATHFINDING FUNCTIONS
# ------------------------------------------------------------
DIRECTIONS_8 = [
    (-1, 0), (1, 0),
    (0, -1), (0, 1),
    (-1, -1), (-1, 1),
    (1, -1), (1, 1)
]

def chebyshev(a, b):
    return max(abs(a[0]-b[0]), abs(a[1]-b[1]))

def neighbors_8(col, row, obstacles):
    for dx, dy in DIRECTIONS_8:
        nx, ny = col + dx, row + dy
        if 0 <= nx < COLS and 0 <= ny < ROWS:
            if (nx, ny) not in obstacles:
                if dx != 0 and dy != 0:
                    if (col+dx, row) in obstacles and (col, row+dy) in obstacles:
                        continue
                yield (nx, ny)

def astar_8dir(start, goal, obstacles):
    if start == goal:
        return [start]
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    f_score = {start: chebyshev(start, goal)}
    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            return reconstruct_path(came_from, current)
        for nbr in neighbors_8(current[0], current[1], obstacles):
            tentative = g_score[current] + 1
            if nbr not in g_score or tentative < g_score[nbr]:
                came_from[nbr] = current
                g_score[nbr] = tentative
                f_score[nbr] = tentative + chebyshev(nbr, goal)
                heapq.heappush(open_set, (f_score[nbr], nbr))
    return []

def reconstruct_path(came_from, current):
    path = []
    while current in came_from:
        path.append(current)
        current = came_from[current]
    path.append(current)
    path.reverse()
    return path

# ------------------------------------------------------------
# HELPER: RANDOM PATROL TARGETS
# ------------------------------------------------------------
def get_random_patrol_target(corridor):
    global start_x, col_spacing, machine_w
    y_min = MENU_HEIGHT // GRID_SIZE
    y_max = ROWS - 1
    if corridor == 1:
        x_min = (start_x + machine_w + 10) // GRID_SIZE
        x_max = (start_x + col_spacing - 10) // GRID_SIZE
    elif corridor == 2:
        x_min = (start_x + col_spacing + machine_w + 10) // GRID_SIZE
        x_max = (start_x + 2*col_spacing - 10) // GRID_SIZE
    else:
        x_min, x_max = 0, COLS - 1
    return (random.randint(x_min, x_max), random.randint(y_min, y_max))

# ------------------------------------------------------------
# HELPER: FIND NEAREST MACHINE IN A COLUMN
# ------------------------------------------------------------
def find_nearest_machine_in_column(cell, col_index):
    candidates = [m for m in machines if m.col_index == col_index and m.count < m.cap and not m.being_serviced]
    if not candidates:
        return None
    def dist(mach):
        center = (mach.rect.centerx // GRID_SIZE, mach.rect.centery // GRID_SIZE)
        return math.hypot(cell[0] - center[0], cell[1] - center[1])
    return min(candidates, key=dist)

# ------------------------------------------------------------
# DYNAMIC OBSTACLE CLASS
# ------------------------------------------------------------
class DynamicObstacle:
    def __init__(self, cell, size=3, lifetime=150):
        self.cell = cell  # top-left grid cell coordinate
        self.size = size  # covers a size x size block
        self.lifetime = lifetime  # update cycles (150 cycles = 15 seconds at 10 fps)
    def update(self):
        self.lifetime -= 1
    def is_expired(self):
        return self.lifetime <= 0
    def get_cells(self):
        cells = set()
        for i in range(self.size):
            for j in range(self.size):
                cells.add((self.cell[0] + i, self.cell[1] + j))
        return cells
    def draw(self, surface):
        x = self.cell[0] * GRID_SIZE
        y = self.cell[1] * GRID_SIZE
        pygame.draw.rect(surface, (0, 0, 0), (x, y, self.size * GRID_SIZE, self.size * GRID_SIZE))

# ------------------------------------------------------------
# MACHINE CLASS
# ------------------------------------------------------------
class Machine:
    def __init__(self, x, y, width, height, sub_height=20, col_index=0):
        self.rect = pygame.Rect(x, y, width, height)
        self.col_index = col_index
        self.sub_color = (128,128,128)
        self.sub_rect = pygame.Rect(x+5, y+5, width-10, sub_height)
        self.being_serviced = False
        self.cooldown = 0
        self.yellow_timer = 0
        if self.col_index in [1, 2]:
            self.offline_timer = 0
        if self.col_index == 1:
            self.count = 0
            self.cap = 5
        elif self.col_index == 2:
            self.count = 0
            self.cap = 2

    def update_stochastically(self):
        if self.cooldown > 0:
            self.cooldown -= 1

        if self.col_index == 0:
            if self.sub_color == (255,255,0):
                self.yellow_timer += 1
                if self.yellow_timer >= 100:
                    self.sub_color = (128,128,128)
                    self.yellow_timer = 0
            else:
                self.yellow_timer = 0
        else:
            if self.sub_color == (255,255,0) and not self.being_serviced:
                self.yellow_timer += 1
                if self.yellow_timer >= 100:
                    self.count = 0
                    self.sub_color = (255,165,0)
                    self.yellow_timer = 0
            else:
                self.yellow_timer = 0

            if self.sub_color == (255,165,0):
                if random.random() < 0.001:
                    self.sub_color = (255,0,0)
                    self.offline_timer = 0
            elif self.sub_color == (255,0,0):
                self.offline_timer += 1
                if self.offline_timer >= 100:
                    self.sub_color = (255,165,0)
                    self.offline_timer = 0

        if self.col_index == 0:
            if self.sub_color == (128,128,128):
                if random.random() < 0.01:
                    self.sub_color = (255,255,0)
                    self.being_serviced = False
        else:
            if self.sub_color == (128,128,128) and self.cooldown == 0:
                self.sub_color = (255,165,0)
            if self.count >= self.cap:
                self.sub_color = (255,255,0)

    def is_yellow(self):
        return self.sub_color == (255,255,0)
    
    def draw(self, surf):
        pygame.draw.rect(surf, (128,128,128), self.rect)
        pygame.draw.rect(surf, self.sub_color, self.sub_rect)
        if self.col_index in [1,2]:
            txt = f"{self.count}/{self.cap}"
            t = font.render(txt, True, (0,0,0))
            surf.blit(t, (self.rect.centerx - t.get_width()//2, self.rect.top - 20))
    
    def get_covered_cells(self):
        covered = set()
        left = self.rect.left // GRID_SIZE
        right = (self.rect.right-1) // GRID_SIZE
        top = self.rect.top // GRID_SIZE
        bottom = (self.rect.bottom-1) // GRID_SIZE
        for cx in range(left, right+1):
            for cy in range(top, bottom+1):
                covered.add((cx, cy))
        return covered

    def get_right_side_service_cell(self, obstacles):
        rx, ry, rw, rh = self.sub_rect
        center_y = int((ry+rh/2.0)//GRID_SIZE)
        right_col = (self.rect.right-1)//GRID_SIZE + 1
        if 0 <= right_col < COLS and 0 <= center_y < ROWS:
            if (right_col, center_y) not in obstacles:
                return (right_col, center_y)
        return None

    def get_left_side_service_cell(self, obstacles):
        rx, ry, rw, rh = self.sub_rect
        center_y = int((ry+rh/2.0)//GRID_SIZE)
        left_col = (self.rect.left)//GRID_SIZE - 1
        if 0 <= left_col < COLS and 0 <= center_y < ROWS:
            if (left_col, center_y) not in obstacles:
                return (left_col, center_y)
        return None

# ------------------------------------------------------------
# ROBOT CLASS (with Handling Time Tracking)
# ------------------------------------------------------------
class Robot:
    def __init__(self, name, color, corridor):
        self.name = name
        self.base_color = color
        self.corridor = corridor
        self.patrol_target = get_random_patrol_target(corridor)
        self.interrupt_target = None
        self.interrupt_machine = None
        self.col, self.row = self.patrol_target
        self.path = []
        self.path_idx = 0
        self.distance_traveled = 0.0
        self.machines_served = 0
        self.carrying = False
        self.handling_time = 0.0  # total time (in seconds) robot remains yellow (carrying)

    def current_cell(self):
        return (self.col, self.row)

    def distance_to(self, cell):
        return chebyshev(self.current_cell(), cell)

    def plan_path(self, obstacles):
        goal = self.interrupt_target if self.interrupt_target else self.patrol_target
        self.path = astar_8dir((self.col, self.row), goal, obstacles)
        self.path_idx = 0
        if not self.path:
            print(f"[DEBUG] {self.name} NO PATH from {self.current_cell()} to {goal}!")

    def service_machine(self, mach, obstacles):
        global throughput
        next_col = None
        if mach.col_index == 0:
            if not self.carrying:
                self.carrying = True
                print(f"[INFO] {self.name} picked up product from col0.")
            mach.sub_color = (128,128,128)
            mach.being_serviced = False
            next_col = 1
        elif mach.col_index == 1:
            if mach.sub_color == (255,165,0):
                if self.carrying:
                    mach.count += 1
                    self.carrying = False
                    print(f"[INFO] {self.name} deposited product into col1 ({mach.count}/{mach.cap}).")
                    mach.cooldown = 20
                    mach.sub_color = (255,165,0)
                else:
                    print(f"[WARN] {self.name} not carrying for col1 deposit!")
                next_col = None
            elif mach.sub_color == (255,255,0):
                if not self.carrying:
                    self.carrying = True
                    print(f"[INFO] {self.name} picked up full load from col1; chaining to col2.")
                else:
                    print(f"[WARN] {self.name} already carrying; cannot pickup from col1.")
                mach.count = 0
                mach.sub_color = (255,165,0)
                next_col = 2
            mach.being_serviced = False
        elif mach.col_index == 2:
            if mach.sub_color == (255,165,0):
                if self.carrying:
                    mach.count += 1
                    self.carrying = False
                    print(f"[INFO] {self.name} deposited product into col2 ({mach.count}/{mach.cap}).")
                    if mach.count >= mach.cap:
                        mach.sub_color = (255,255,0)
                else:
                    print(f"[WARN] {self.name} not carrying for col2 deposit!")
                next_col = None
                mach.being_serviced = False
            elif mach.sub_color == (255,255,0):
                throughput += 1
                print(f"[INFO] {self.name} serviced col2 machine. Throughput={throughput}")
                mach.count = 0
                mach.sub_color = (255,165,0)
                mach.cooldown = 20
                self.carrying = False
                next_col = None
                mach.being_serviced = False
        self.machines_served += 1
        return next_col

    def plan_patrol(self, obstacles):
        self.patrol_target = get_random_patrol_target(self.corridor)
        self.plan_path(obstacles)

    def update(self, obstacles, machines):
        if not self.path:
            self.plan_path(obstacles)
            return
        prev = self.current_cell()
        if self.path_idx < len(self.path):
            c, r = self.path[self.path_idx]
            self.col, self.row = c, r
            self.path_idx += 1
            dx = self.col - prev[0]
            dy = self.row - prev[1]
            self.distance_traveled += math.sqrt(dx*dx + dy*dy)
        else:
            if self.interrupt_target and self.interrupt_machine:
                next_col = self.service_machine(self.interrupt_machine, obstacles)
                self.interrupt_target = None
                self.interrupt_machine = None
                if next_col is not None:
                    target = find_nearest_machine_in_column(self.current_cell(), next_col)
                    if target:
                        svc_cell = target.get_left_side_service_cell(obstacles)
                        if svc_cell:
                            self.interrupt_target = svc_cell
                            self.interrupt_machine = target
                            target.being_serviced = True
                            print(f"[INFO] {self.name} chaining to machine {target.rect} in col{next_col}.")
                        else:
                            print(f"[INFO] {self.name} waiting for valid deposit cell in col{next_col}.")
                    else:
                        print(f"[INFO] {self.name} found no machine in col{next_col}; waiting.")
                else:
                    self.plan_patrol(obstacles)
            else:
                self.plan_patrol(obstacles)
            self.plan_path(obstacles)
        # If the robot is carrying (yellow), add handling time (each tick ~0.1s)
        if self.carrying:
            self.handling_time += 0.1

    def draw(self, surf):
        colr = (255,255,0) if self.carrying else self.base_color
        px = self.col * GRID_SIZE
        py = self.row * GRID_SIZE
        size = int(GRID_SIZE*0.8)
        off = (GRID_SIZE-size)//2
        pygame.draw.rect(surf, colr, (px+off, py+off, size, size))

# ------------------------------------------------------------
# GLOBAL LAYOUT PARAMETERS
# ------------------------------------------------------------
start_x = 200
col_spacing = 200
machine_w = 50

machines = []
machine_columns = 3
machines_per_column = 4
row_spacing = 30
machine_h = 100
start_y = 50

for col in range(machine_columns):
    for i in range(machines_per_column):
        x = start_x + col * col_spacing
        y = start_y + i * (machine_h + row_spacing)
        m = Machine(x, y, machine_w, machine_h, sub_height=20, col_index=col)
        if col == 1:
            m.count = 0
            m.cap = 5
        elif col == 2:
            m.count = 0
            m.cap = 2
        machines.append(m)

def build_obstacles():
    obs = set()
    for m in machines:
        obs.update(m.get_covered_cells())
    for obst in dynamic_obstacles:
        obs.update(obst.get_cells())
    return obs

obstacles = build_obstacles()

robots = [
    Robot("R1", (0,0,255), corridor=1),
    Robot("R2", (255,0,0), corridor=1),
    Robot("R3", (0,255,0), corridor=2),
    Robot("R4", (255,128,0), corridor=2),
]

def find_service_robot(cell, threshold=5, require_carrying=None):
    nearest = None
    nd = float('inf')
    farthest = None
    for r in robots:
        if require_carrying is not None:
            if require_carrying and not r.carrying:
                continue
            if (not require_carrying) and r.carrying:
                continue
        d = r.distance_to(cell)
        if d < nd:
            nearest = r
            nd = d
        if farthest is None or d > farthest.distance_to(cell):
            farthest = r
    if nearest is None:
        return None
    return nearest if nd <= threshold else farthest

menu_bar_rect = pygame.Rect(0, 0, WIDTH, MENU_HEIGHT)
stats_button_rect = pygame.Rect(10, 5, 100, 20)
show_statistics = False

def draw_menu_bar(surface):
    pygame.draw.rect(surface, (200,200,200), menu_bar_rect)
    pygame.draw.rect(surface, (150,150,150), stats_button_rect)
    t = font.render("Statistics", True, (0,0,0))
    surface.blit(t, (stats_button_rect.x+5, stats_button_rect.y+2))

def draw_statistics_overlay(surface):
    overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    overlay.fill((50,50,50,200))
    surface.blit(overlay, (0,0))
    header = font.render("Robot Statistics", True, (255,255,255))
    surface.blit(header, (WIDTH//2 - header.get_width()//2, 50))
    sy = 100
    lh = 25
    for idx, r in enumerate(robots):
        line = f"{r.name}: Dist={r.distance_traveled:.2f}, Served={r.machines_served}, Handling Time={r.handling_time:.1f}s"
        ls = font.render(line, True, (255,255,255))
        surface.blit(ls, (WIDTH//2 - ls.get_width()//2, sy+idx*lh))
    thr_line = font.render(f"Throughput={throughput}", True, (255,255,255))
    surface.blit(thr_line, (WIDTH//2 - thr_line.get_width()//2, sy+len(robots)*lh+30))
    closeb = pygame.Rect(WIDTH//2 - 40, sy+len(robots)*lh+60, 80, 25)
    pygame.draw.rect(surface, (150,150,150), closeb)
    ctext = font.render("Close", True, (0,0,0))
    surface.blit(ctext, (closeb.x+10, closeb.y+3))
    return closeb

running = True
while running:
    clock.tick(10)
    # Update dynamic obstacles:
    for obst in dynamic_obstacles[:]:
        obst.update()
        if obst.is_expired():
            dynamic_obstacles.remove(obst)
    # Spawn a new dynamic obstacle with a very low chance.
    obstacle_size = 3
    if random.random() < 0.005:
        corridor = random.choice([1, 2])
        if corridor == 1:
            x_min = (start_x + machine_w + 10) // GRID_SIZE
            x_max = (start_x + col_spacing - 10) // GRID_SIZE - obstacle_size + 1
        else:
            x_min = (start_x + col_spacing + machine_w + 10) // GRID_SIZE
            x_max = (start_x + 2*col_spacing - 10) // GRID_SIZE - obstacle_size + 1
        y_min = MENU_HEIGHT // GRID_SIZE
        y_max = ROWS - obstacle_size
        cell = (random.randint(x_min, x_max), random.randint(y_min, y_max))
        dynamic_obstacles.append(DynamicObstacle(cell, size=obstacle_size))
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.MOUSEBUTTONDOWN:
            mx, my = pygame.mouse.get_pos()
            if menu_bar_rect.collidepoint(mx, my):
                if stats_button_rect.collidepoint(mx, my):
                    show_statistics = True
            if show_statistics:
                cb = draw_statistics_overlay(window)
                if cb.collidepoint(mx, my):
                    show_statistics = False

    if show_statistics:
        window.fill((255,255,255))
        draw_menu_bar(window)
        for m in machines:
            m.draw(window)
        for r in robots:
            r.draw(window)
        draw_statistics_overlay(window)
        pygame.display.flip()
        continue

    for m in machines:
        m.update_stochastically()
    obstacles = build_obstacles()

    # --- Column 0: Pickup (if robot not carrying) ---
    for m in machines:
        if m.col_index == 0 and m.sub_color == (255,255,0) and not m.being_serviced:
            cell = m.get_right_side_service_cell(obstacles)
            if cell:
                chosen = find_service_robot(cell, threshold=5, require_carrying=False)
                if chosen:
                    chosen.interrupt_target = cell
                    chosen.interrupt_machine = m
                    chosen.plan_path(obstacles)
                    m.being_serviced = True
                    print(f"[INFO] {chosen.name} picks up from col0 machine {m.rect}")

    # --- Column 1 Events ---
    deposit_candidates_col1 = [m for m in machines if m.col_index == 1 
                               and m.sub_color == (255,165,0)
                               and m.count < m.cap 
                               and not m.being_serviced]
    for robot in [r for r in robots if r.carrying and r.interrupt_target is None]:
        if deposit_candidates_col1:
            target = min(deposit_candidates_col1, key=lambda m: math.hypot(
                robot.col - (m.rect.centerx // GRID_SIZE),
                robot.row - (m.rect.centery // GRID_SIZE)
            ))
            cell = target.get_left_side_service_cell(obstacles)
            if cell:
                robot.interrupt_target = cell
                robot.interrupt_machine = target
                robot.plan_path(obstacles)
                target.being_serviced = True
                print(f"[INFO] {robot.name} deposits to col1 machine {target.rect}")
                deposit_candidates_col1.remove(target)
    for m in machines:
        if m.col_index == 1 and m.is_yellow() and not m.being_serviced:
            cell = m.get_right_side_service_cell(obstacles)
            if cell:
                chosen = find_service_robot(cell, threshold=5, require_carrying=False)
                if chosen:
                    chosen.interrupt_target = cell
                    chosen.interrupt_machine = m
                    chosen.plan_path(obstacles)
                    m.being_serviced = True
                    print(f"[INFO] {chosen.name} picks up full load from col1 machine {m.rect}")

    # --- Column 2 Events ---
    deposit_candidates_col2 = [m for m in machines if m.col_index == 2 
                               and m.sub_color == (255,165,0)
                               and m.count < m.cap 
                               and not m.being_serviced]
    for robot in [r for r in robots if r.carrying and r.interrupt_target is None]:
        if deposit_candidates_col2:
            target = min(deposit_candidates_col2, key=lambda m: math.hypot(
                robot.col - (m.rect.centerx // GRID_SIZE),
                robot.row - (m.rect.centery // GRID_SIZE)
            ))
            cell = target.get_left_side_service_cell(obstacles)
            if cell:
                robot.interrupt_target = cell
                robot.interrupt_machine = target
                robot.plan_path(obstacles)
                target.being_serviced = True
                print(f"[INFO] {robot.name} deposits to col2 machine {target.rect}")
                deposit_candidates_col2.remove(target)
    for m in machines:
        if m.col_index == 2 and m.is_yellow() and not m.being_serviced:
            cell = m.get_right_side_service_cell(obstacles)
            if cell:
                chosen = find_service_robot(cell, threshold=5, require_carrying=None)
                if chosen:
                    chosen.interrupt_target = cell
                    chosen.interrupt_machine = m
                    chosen.plan_path(obstacles)
                    m.being_serviced = True
                    print(f"[INFO] {chosen.name} services col2 machine {m.rect}")

    for r in robots:
        r.update(obstacles, machines)

    window.fill((255,255,255))
    draw_menu_bar(window)
    sim_surface = pygame.Surface((WIDTH, HEIGHT - MENU_HEIGHT))
    sim_surface.fill((255,255,255))
    for m in machines:
        m.draw(sim_surface)
    for r in robots:
        r.draw(sim_surface)
    for obst in dynamic_obstacles:
        obst.draw(sim_surface)
    window.blit(sim_surface, (0, MENU_HEIGHT))
    pygame.display.flip()

pygame.quit()
sys.exit()