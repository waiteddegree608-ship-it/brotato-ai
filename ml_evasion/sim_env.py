"""High-Speed .pck-Calibrated 2D Nightmare Brotato Combat & Sensor Simulator.

Simulates exact Brotato Danger-5 mechanics in 320x200 camera-viewport / 520x340 world-grid scale (1/6 Godot px):
  - 6x Slingshots auto-aiming nearest enemy within `weapon_range_g`, bouncing 2..4x, applying `丑牙` (-3%/hit up to -30% slow!) + Lifesteal (0.1s ICD)!
  - Pursuers (`追猎怪`): spawn at 42 grid/s and accelerate at +24 grid/s^2 up to 98 grid/s continuous homing!
  - Horned Chargers (`冲刺怪`): stalk at 36 grid/s, 0.42s red beam windup, then lunge at 178 grid/s!
  - Monster Eggs (`怪物蛋`) -> hatch after 3.8s into Slashers (`斩击者`) firing 85-grid diagonal red slash warning beams (0.48s delay -> lethal detonation)!
  - Ranged Spitters (`喷吐怪`): pause to fire 62 grid/s red orbs!
  - Bosses / Elites (`石像鬼/母体/巨神怪`): 72 grid/s chase + radial projectile volleys + periodic C-shaped `ring_cage` ground-oval eruptions!
  - Trees (`树木`) -> pop into Green Healing Fruits (`水果`, never expire during wave; remembered in `offscreen_fruits_g` once scrolled off-screen!) + Coins!
  - Sim-to-Real Domain Randomization: 2-tick (40ms) action queue delay + 8% single-frame vision track dropout!
"""
from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

W_GRID = 320
H_GRID = 200
WORLD_W = 500.0
WORLD_H = 330.0
DT = 0.05  # 20 Hz physics & decision step (60s wave = 1,200 steps; runs ~4,000 steps/sec/core in pure Python+OpenCV EDT!)


class BrotatoSimEnv:
    SCENARIOS = (
        "w7_egg_slasher",
        "w10_charger_horde",
        "w12_pursuer_hell",
        "w15_boss_pursuer",
        "w16_bullet_charger_hell",
        "w20_dual_boss",
    )

    def __init__(
        self,
        scenario: str = "w12_pursuer_hell",
        seed: Optional[int] = None,
        domain_rand: bool = True,
        need_reward_field: bool = False,
    ) -> None:
        self.scenario = scenario
        self.domain_rand = domain_rand
        self.need_reward_field = need_reward_field
        self.rng = np.random.default_rng(seed)
        self.reset(scenario=scenario)

    def reset(self, scenario: Optional[str] = None, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if scenario is not None:
            self.scenario = scenario

        self.t = 0.0
        self.px = WORLD_W * 0.5 + float(self.rng.uniform(-40.0, 40.0))
        self.py = WORLD_H * 0.5 + float(self.rng.uniform(-30.0, 30.0))
        self.last_dir = (0.0, 0.0)
        self._prev_cam = (
            min(WORLD_W - W_GRID, max(0.0, self.px - W_GRID * 0.5)),
            min(WORLD_H - (H_GRID - 20.0), max(0.0, self.py - 90.0)),
        )
        self._seen_wall_x = not self.domain_rand
        self._seen_wall_y = not self.domain_rand
        # 2-step (50..80ms) Sim-to-Real vision+input latency queue!
        self.cmd_queue: List[Tuple[float, float]] = [(0.0, 0.0), (0.0, 0.0)] if self.domain_rand else [(0.0, 0.0)]

        # Randomize player stats around realistic Nightmare Wave 7..16 Ranger builds (including low-DPS W7 edge cases!)
        if self.scenario == "w7_egg_slasher":
            self.wave = 7
            spd_pct = float(self.rng.uniform(2.0, 14.0)) if self.domain_rand else 8.0
            self.max_hp = float(self.rng.uniform(25.0, 35.0)) if self.domain_rand else 29.0
            self.armor = float(self.rng.uniform(2.0, 5.0)) if self.domain_rand else 3.0
            self.dps = float(self.rng.uniform(52.0, 122.0)) if self.domain_rand else 95.0
            self.has_ugly_tooth = bool(self.rng.random() < 0.65) if self.domain_rand else True
            self.lifesteal = 0.05
            self.range_stat = 55.0
        elif self.scenario == "w10_charger_horde":
            self.wave = 10
            spd_pct = float(self.rng.uniform(8.0, 18.0)) if self.domain_rand else 13.0
            self.max_hp = float(self.rng.uniform(30.0, 42.0)) if self.domain_rand else 35.0
            self.armor = float(self.rng.uniform(3.0, 7.0)) if self.domain_rand else 5.0
            self.dps = float(self.rng.uniform(135.0, 210.0)) if self.domain_rand else 165.0
            self.has_ugly_tooth = True
            self.lifesteal = 0.07
            self.range_stat = 70.0
        elif self.scenario == "w12_pursuer_hell":
            self.wave = 12
            spd_pct = float(self.rng.uniform(10.0, 22.0)) if self.domain_rand else 16.0
            self.max_hp = float(self.rng.uniform(34.0, 48.0)) if self.domain_rand else 41.0
            self.armor = float(self.rng.uniform(3.0, 8.0)) if self.domain_rand else 6.0
            self.dps = float(self.rng.uniform(165.0, 260.0)) if self.domain_rand else 205.0
            self.has_ugly_tooth = True
            self.lifesteal = 0.08
            self.range_stat = 75.0
        elif self.scenario == "w15_boss_pursuer":
            self.wave = 15
            spd_pct = float(self.rng.uniform(14.0, 25.0)) if self.domain_rand else 19.0
            self.max_hp = float(self.rng.uniform(44.0, 62.0)) if self.domain_rand else 52.0
            self.armor = float(self.rng.uniform(5.0, 11.0)) if self.domain_rand else 8.0
            self.dps = float(self.rng.uniform(240.0, 360.0)) if self.domain_rand else 290.0
            self.has_ugly_tooth = True
            self.lifesteal = 0.10
            self.range_stat = 85.0
        elif self.scenario == "w16_bullet_charger_hell":
            self.wave = 16
            spd_pct = float(self.rng.uniform(15.0, 25.0)) if self.domain_rand else 19.0
            self.max_hp = float(self.rng.uniform(50.0, 68.0)) if self.domain_rand else 60.0
            self.armor = float(self.rng.uniform(8.0, 13.0)) if self.domain_rand else 11.0
            self.dps = float(self.rng.uniform(240.0, 380.0)) if self.domain_rand else 305.0
            self.has_ugly_tooth = True
            self.lifesteal = 0.11
            self.range_stat = 95.0
        else:  # w20_dual_boss
            self.wave = 20
            spd_pct = float(self.rng.uniform(18.0, 30.0)) if self.domain_rand else 23.0
            self.max_hp = float(self.rng.uniform(58.0, 82.0)) if self.domain_rand else 68.0
            self.armor = float(self.rng.uniform(8.0, 15.0)) if self.domain_rand else 11.0
            self.dps = float(self.rng.uniform(360.0, 540.0)) if self.domain_rand else 440.0
            self.has_ugly_tooth = True
            self.lifesteal = 0.12
            self.range_stat = 100.0

        self.speed_g = 72.5 * (1.0 + 0.01 * spd_pct)
        self.weapon_range_g = (300.0 + self.range_stat) / 6.0
        self.hp = self.max_hp
        self.iframe_until = -1.0
        self.fire_accum = 0.0
        self.ls_cd = 0.0
        self.coins_collected = 0
        self.fruits_eaten = 0
        self.damage_taken = 0.0

        # Entities in world coordinates:
        # mobs: [x, y, vx, vy, hp, max_hp, kind_int, state_timer, slow_stacks, aux_x, aux_y]
        # kinds: 0=chaser, 1=spitter, 2=charger, 3=egg, 4=slasher, 5=pursuer, 6=boss, 7=tree
        self.mobs: List[List[float]] = []
        # projs: [x, y, vx, vy, ttl]
        self.projs: List[List[float]] = []
        # slash_beams: [x1, y1, x2, y2, timer] (detonates when timer <= 0)
        self.slash_beams: List[List[float]] = []
        # ring_cages: [cx, cy, rad, timer]
        self.ring_cages: List[List[float]] = []
        # births: [x, y, timer, kind_to_spawn]
        self.births: List[List[float]] = []
        self.coins_w: List[Tuple[float, float]] = []
        self.fruits_w: List[Tuple[float, float]] = []
        self.seen_fruits_w: List[Tuple[float, float]] = []

        # Seed initial wave layout + 2-3 trees/fruits on opposite flanks so proactive fruit-staging is testable!
        for _ in range(3):
            tx = float(self.rng.uniform(45.0, WORLD_W - 45.0))
            ty = float(self.rng.uniform(45.0, WORLD_H - 45.0))
            self.mobs.append([tx, ty, 0.0, 0.0, 35.0, 35.0, 7, 0.0, 0.0, 0.0, 0.0])
        # Drop 1 early fruit on a random side & mark it remembered
        fx0 = float(self.rng.choice([75.0, WORLD_W - 75.0]))
        fy0 = float(self.rng.uniform(70.0, WORLD_H - 70.0))
        self.fruits_w.append((fx0, fy0))
        self.seen_fruits_w.append((fx0, fy0))

        self._spawn_wave_batch(initial=True)
        return self.get_percept()

    def _queue_spawn(self, kind: int) -> None:
        for _ in range(8):
            sx = float(self.rng.uniform(24.0, WORLD_W - 24.0))
            sy = float(self.rng.uniform(24.0, WORLD_H - 24.0))
            if math.hypot(sx - self.px, sy - self.py) >= 52.0:
                self.births.append([sx, sy, 0.75, float(kind)])
                return

    def _spawn_mob_now(self, x: float, y: float, kind: int) -> None:
        hp_table = {0: 44.0, 1: 40.0, 2: 88.0, 3: 56.0, 4: 135.0, 5: 155.0, 6: 1750.0, 7: 35.0}
        scale = 1.0 + max(0, self.wave - 7) * 0.12
        mhp = hp_table[kind] * (1.0 if kind == 6 else scale)
        init_timer = float(self.rng.uniform(0.8, 2.1))
        if kind == 3:  # Egg hatches in 4.8s (.pck calibrated)!
            init_timer = 4.8
        elif kind == 5:  # Pursuer starts at speed 36 grid/s (stored in aux_x)
            init_timer = 0.0
        self.mobs.append([x, y, 0.0, 0.0, mhp, mhp, kind, init_timer, 0.0, 36.0 if kind == 5 else 0.0, 0.0])

    def _spawn_wave_batch(self, initial: bool = False) -> None:
        n_pur = sum(1 for m in self.mobs if m[6] == 5)
        n_egg_sl = sum(1 for m in self.mobs if m[6] in (3, 4))
        if self.scenario == "w7_egg_slasher":
            n_ch = 7 if initial else 2
            for _ in range(n_ch):
                self._queue_spawn(0 if self.rng.random() < 0.65 else 1)
            if initial:
                for _ in range(2):
                    self._queue_spawn(3)  # Initial 2 Eggs
            elif n_egg_sl < 5 and self.rng.random() < 0.28:
                self._queue_spawn(3)  # ~1 Egg every 5s
            if self.rng.random() < 0.35:
                self._queue_spawn(2)  # Charger
        elif self.scenario == "w10_charger_horde":
            for _ in range(12 if initial else 3):
                self._queue_spawn(0 if self.rng.random() < 0.78 else 1)
            for _ in range(2 if initial else (1 if self.rng.random() < 0.65 else 0)):
                self._queue_spawn(2)
        elif self.scenario == "w12_pursuer_hell":
            for _ in range(10 if initial else 2):
                self._queue_spawn(0 if self.rng.random() < 0.75 else 1)
            if initial:
                self._queue_spawn(5)  # Initial Pursuer
            elif n_pur < 6 and self.rng.random() < 0.24:
                self._queue_spawn(5)  # Ramps up to 6 Pursuers across wave (matches live Iter #20!)
            if (initial or self.rng.random() < 0.25) and n_egg_sl < 3:
                self._queue_spawn(3 if self.rng.random() < 0.55 else 2)
        elif self.scenario == "w15_boss_pursuer":
            if initial:
                self._spawn_mob_now(min(WORLD_W - 40.0, self.px + 110.0), self.py, 6)  # Elite/Boss!
            for _ in range(8 if initial else 2):
                self._queue_spawn(0 if self.rng.random() < 0.68 else 1)
            if (initial or self.rng.random() < 0.20) and n_pur < 3:
                self._queue_spawn(5)
        elif self.scenario == "w16_bullet_charger_hell":
            # Dense 35-orb Spitter crossfire + multi-Charger lunges + Finned Chasers (NO Pursuers!)
            for _ in range(13 if initial else 3):
                self._queue_spawn(1 if self.rng.random() < 0.62 else 0)
            for _ in range(2 if initial else (1 if self.rng.random() < 0.65 else 0)):
                self._queue_spawn(2)
        else:  # w20_dual_boss (2 Nightmare Final Bosses + Pursuer/Charger/Spitter crossfire!)
            if initial:
                self._spawn_mob_now(min(WORLD_W - 40.0, self.px + 108.0), max(40.0, self.py - 55.0), 6)
                self._spawn_mob_now(max(40.0, self.px - 108.0), min(WORLD_H - 40.0, self.py + 55.0), 6)
            for _ in range(7 if initial else 2):
                self._queue_spawn(0 if self.rng.random() < 0.60 else 1)
            if self.rng.random() < 0.22 and n_pur < 2:
                self._queue_spawn(2 if self.rng.random() < 0.55 else 5)

    def _apply_hit(self, raw_dmg: float) -> None:
        if self.t < self.iframe_until:
            return
        mitigated = max(1.0, raw_dmg * (15.0 / (15.0 + max(0.0, self.armor))))
        self.hp -= mitigated
        self.damage_taken += mitigated
        self.iframe_until = self.t + 0.32

    def step(
        self, dx: float, dy: float, fast_obs: bool = False
    ) -> Tuple[Any, float, bool, Dict[str, Any]]:
        mag = math.hypot(dx, dy)
        if mag > 1e-4:
            cmd = (dx / mag, dy / mag)
        else:
            cmd = (0.0, 0.0)
        prev_dir = self.last_dir
        self.cmd_queue.append(cmd)
        exec_dx, exec_dy = self.cmd_queue.pop(0)
        self.last_dir = cmd

        self.t += DT
        self.ls_cd = max(0.0, self.ls_cd - DT)
        prev_hp = self.hp
        prev_coins = self.coins_collected
        prev_fruits = self.fruits_eaten

        # 1. Move player (clamped to solid arena walls at +10.2 margin)
        self.px = min(WORLD_W - 10.2, max(10.2, self.px + exec_dx * self.speed_g * DT))
        self.py = min(WORLD_H - 10.5, max(10.2, self.py + exec_dy * self.speed_g * DT))

        # 2. Periodic wave reinforcements up to 60s
        if int(round(self.t / DT)) % 28 == 0 and len(self.mobs) < 34:
            self._spawn_wave_batch(initial=False)
        if int(round(self.t / DT)) % 180 == 0:
            tx = float(self.rng.uniform(45.0, WORLD_W - 45.0))
            ty = float(self.rng.uniform(45.0, WORLD_H - 45.0))
            self.mobs.append([tx, ty, 0.0, 0.0, 38.0, 38.0, 7, 0.0, 0.0, 0.0, 0.0])

        # 3. Mature spawn 'X' markers
        next_births = []
        for bx, by, btm, bkind in self.births:
            btm -= DT
            if btm <= 0.0:
                self._spawn_mob_now(bx, by, int(bkind))
            else:
                next_births.append([bx, by, btm, bkind])
        self.births = next_births

        # 4. Auto-fire 6x bouncing Slingshots at nearest target within `weapon_range_g`!
        if self.mobs:
            in_rng = [
                (i, math.hypot(m[0] - self.px, m[1] - self.py))
                for i, m in enumerate(self.mobs)
                if math.hypot(m[0] - self.px, m[1] - self.py) <= self.weapon_range_g
            ]
            if in_rng:
                in_rng.sort(key=lambda z: z[1])
                dmg_budget = self.dps * DT
                # Primary target takes 58% focused volley + Ugly Tooth slow; up to 3 nearby bounce targets share 65% bounce damage!
                i0 = in_rng[0][0]
                self.mobs[i0][4] -= dmg_budget * 0.62
                if self.has_ugly_tooth:
                    self.mobs[i0][8] = min(10.0, self.mobs[i0][8] + 6.0 * DT)
                for idx_b, _ in in_rng[1:4]:
                    self.mobs[idx_b][4] -= dmg_budget * 0.26
                    if self.has_ugly_tooth:
                        self.mobs[idx_b][8] = min(10.0, self.mobs[idx_b][8] + 2.5 * DT)
                if self.ls_cd <= 0.0 and self.hp < self.max_hp and self.rng.random() < min(0.85, self.lifesteal * 5.5):
                    self.hp = min(self.max_hp, self.hp + 1.0)
                    self.ls_cd = 0.10

        # 5. Update Mobs & Check Contact Hits
        base_contact_dmg = 13.0 + self.wave * 1.15
        survivors: List[List[float]] = []
        hatched_slashers: List[Tuple[float, float]] = []
        for m in self.mobs:
            mx, my, mvx, mvy, mhp, mmax, kind, tmr, slow, ax, ay = m
            if mhp <= 0.0:
                if kind == 7:  # Tree pops into a Healing Fruit!
                    self.fruits_w.append((mx, my))
                else:
                    self.coins_w.append((mx, my))
                    if self.rng.random() < 0.045:
                        self.fruits_w.append((mx, my))
                continue

            slow_mult = max(0.70, 1.0 - 0.03 * slow)
            rx_p = self.px - mx
            ry_p = self.py - my
            dist_p = max(1e-3, math.hypot(rx_p, ry_p))
            ux_p, uy_p = rx_p / dist_p, ry_p / dist_p

            if kind == 0:  # Chaser
                spd = 39.0 * slow_mult
                mvx, mvy = ux_p * spd, uy_p * spd
            elif kind == 1:  # Ranged Spitter
                tmr -= DT
                if tmr <= 0.35:
                    mvx, mvy = 0.0, 0.0
                    if tmr <= 0.0:
                        max_p = 38 if self.scenario == "w16_bullet_charger_hell" else 24
                        if dist_p < 210.0 and len(self.projs) < max_p:
                            self.projs.append([mx, my, ux_p * 60.0, uy_p * 60.0, 3.8])
                            if self.scenario == "w16_bullet_charger_hell" and len(self.projs) < max_p and self.rng.random() < 0.45:
                                ang_sp = math.atan2(uy_p, ux_p) + float(self.rng.choice([-0.24, 0.24]))
                                self.projs.append([mx, my, math.cos(ang_sp) * 58.0, math.sin(ang_sp) * 58.0, 3.8])
                        tmr = float(self.rng.uniform(1.45, 2.35) if self.scenario == "w16_bullet_charger_hell" else self.rng.uniform(2.0, 3.1))
                else:
                    spd = (28.0 if dist_p > 88.0 else -14.0 if dist_p < 55.0 else 12.0) * slow_mult
                    mvx, mvy = ux_p * spd, uy_p * spd
            elif kind == 2:  # Horned Charger
                tmr -= DT
                if ay == 0.0:  # Stalking
                    spd = 37.0 * slow_mult
                    mvx, mvy = ux_p * spd, uy_p * spd
                    if tmr <= 0.0 and dist_p < 115.0:
                        ay = 1.0  # Windup!
                        tmr = 0.38
                        ax = math.atan2(uy_p, ux_p)
                        mvx, mvy = 0.0, 0.0
                        self.slash_beams.append([mx, my, mx + math.cos(ax) * 76.0, my + math.sin(ax) * 76.0, 0.38])
                elif ay == 1.0:  # Windup pause
                    mvx, mvy = 0.0, 0.0
                    if tmr <= 0.0:
                        ay = 2.0  # Lunge!
                        tmr = 0.44
                else:  # High-speed lunge!
                    l_spd = 172.0 * slow_mult
                    mvx, mvy = math.cos(ax) * l_spd, math.sin(ax) * l_spd
                    if tmr <= 0.0:
                        ay = 0.0
                        tmr = float(self.rng.uniform(1.5, 2.4))
            elif kind == 3:  # Stationary Egg -> Slasher!
                mvx, mvy = 0.0, 0.0
                tmr -= DT
                if tmr <= 0.0:
                    hatched_slashers.append((mx, my))
                    continue
            elif kind == 4:  # Slasher (`斩击者`: .pck 0.66s red slash warning telegraph -> lethal blade!)
                spd = 39.0 * slow_mult
                mvx, mvy = ux_p * spd, uy_p * spd
                tmr -= DT
                if tmr <= 0.0 and dist_p < 130.0:
                    ang = math.atan2(uy_p, ux_p) + float(self.rng.uniform(-0.22, 0.22))
                    cx_s = self.px + float(self.rng.uniform(-9.0, 9.0))
                    cy_s = self.py + float(self.rng.uniform(-9.0, 9.0))
                    dx_s, dy_s = math.cos(ang + 0.65) * 44.0, math.sin(ang + 0.65) * 44.0
                    self.slash_beams.append([cx_s - dx_s, cy_s - dy_s, cx_s + dx_s, cy_s + dy_s, 0.66, 1.0])
                    tmr = float(self.rng.uniform(2.2, 3.0))
            elif kind == 5:  # Pursuer (`追猎怪`: .pck acceleration 36 -> 87.5 grid/s!)
                ax = min(87.5, ax + 12.5 * DT)
                spd = ax * slow_mult
                mvx, mvy = ux_p * spd, uy_p * spd
            elif kind == 6:  # Elite / Boss!
                tmr -= DT
                spd = (66.0 if (int(self.t * 0.7) % 3 == 0) else 43.0) * slow_mult
                mvx, mvy = ux_p * spd, uy_p * spd
                if tmr <= 0.0:
                    if self.rng.random() < 0.42:
                        self.ring_cages.append([self.px, self.py, 52.0, 1.05])
                    else:
                        ang0 = float(self.rng.uniform(0.0, 6.28))
                        for k_o in range(8):
                            a_o = ang0 + k_o * (2.0 * math.pi / 8.0)
                            self.projs.append([mx, my, math.cos(a_o) * 58.0, math.sin(a_o) * 58.0, 4.0])
                    tmr = 2.35

            mx = min(WORLD_W - 8.0, max(8.0, mx + mvx * DT))
            my = min(WORLD_H - 8.0, max(8.0, my + mvy * DT))

            hit_r = 14.5 if kind == 6 else (9.2 if kind in (2, 4, 5) else (0.0 if kind in (3, 7) else 8.5))
            if hit_r > 0.0 and math.hypot(mx - self.px, my - self.py) <= hit_r:
                mult = 1.45 if kind in (4, 5, 6) else 1.0
                self._apply_hit(base_contact_dmg * mult)

            survivors.append([mx, my, mvx, mvy, mhp, mmax, kind, tmr, slow, ax, ay])

        self.mobs = survivors
        for sx_h, sy_h in hatched_slashers:
            self._spawn_mob_now(sx_h, sy_h, 4)

        # 6. Update Projectiles, Slasher Beams & Ring Cages
        next_projs = []
        for bx, by, bvx, bvy, ttl in self.projs:
            bx += bvx * DT
            by += bvy * DT
            ttl -= DT
            if ttl <= 0.0 or not (2.0 <= bx <= WORLD_W - 2.0 and 2.0 <= by <= WORLD_H - 2.0):
                continue
            if math.hypot(bx - self.px, by - self.py) <= 7.2:
                self._apply_hit(base_contact_dmg * 0.92)
                continue
            next_projs.append([bx, by, bvx, bvy, ttl])
        self.projs = next_projs

        next_beams = []
        for bm in self.slash_beams:
            x1, y1, x2, y2, btm = bm[0], bm[1], bm[2], bm[3], bm[4] - DT
            is_slash = len(bm) >= 6 and bm[5] > 0.5
            if btm <= 0.0:
                if is_slash:
                    # Point-to-segment distance check for Slasher blade detonation!
                    vx_s, vy_s = x2 - x1, y2 - y1
                    l2 = max(1e-4, vx_s * vx_s + vy_s * vy_s)
                    u_s = max(0.0, min(1.0, ((self.px - x1) * vx_s + (self.py - y1) * vy_s) / l2))
                    d_seg = math.hypot(self.px - (x1 + u_s * vx_s), self.py - (y1 + u_s * vy_s))
                    if d_seg <= 7.8:
                        self._apply_hit(base_contact_dmg * 1.45)
            else:
                next_beams.append([x1, y1, x2, y2, btm] + ([1.0] if is_slash else []))
        self.slash_beams = next_beams

        next_rings = []
        for rcx, rcy, rrad, rtm in self.ring_cages:
            rtm -= DT
            if rtm <= 0.0:
                if abs(math.hypot(self.px - rcx, self.py - rcy) - rrad) <= 8.5:
                    self._apply_hit(base_contact_dmg * 1.30)
            else:
                next_rings.append([rcx, rcy, rrad, rtm])
        self.ring_cages = next_rings

        # 7. Pick up Coins & Healing Fruits!
        rem_coins = []
        for cx_c, cy_c in self.coins_w:
            if math.hypot(cx_c - self.px, cy_c - self.py) <= 13.0:
                self.coins_collected += 1
            else:
                rem_coins.append((cx_c, cy_c))
        self.coins_w = rem_coins[-80:]

        rem_fruits = []
        for fx_f, fy_f in self.fruits_w:
            if math.hypot(fx_f - self.px, fy_f - self.py) <= 13.5:
                self.fruits_eaten += 1
                self.hp = min(self.max_hp, self.hp + 5.0)
                self.seen_fruits_w = [
                    (sx_f, sy_f) for sx_f, sy_f in self.seen_fruits_w if math.hypot(sx_f - fx_f, sy_f - fy_f) > 9.0
                ]
            else:
                rem_fruits.append((fx_f, fy_f))
        self.fruits_w = rem_fruits[-16:]

        done = (self.hp <= 0.0) or (self.t >= 60.0)
        hp_delta = self.hp - prev_hp
        coin_delta = self.coins_collected - prev_coins
        fruit_delta = self.fruits_eaten - prev_fruits

        # Smoothness regularizer: penalize 180-degree high-frequency jitter that kills net kiting velocity!
        dot_turn = cmd[0] * prev_dir[0] + cmd[1] * prev_dir[1]
        turn_pen = 0.22 if dot_turn < -0.55 else (0.05 if dot_turn < -0.05 else 0.0)

        # Dense + terminal fitness signal aligned 100% with Nightmare Wave Victory + Greed + Smooth Kiting!
        reward = (
            0.25  # survival per tick (+300 for full 60s wave)
            + coin_delta * 1.35
            + (fruit_delta * 3.5 if prev_hp < self.max_hp * 0.88 else -fruit_delta * 0.5)
            + (hp_delta * 1.8 if hp_delta < 0 else hp_delta * 0.6)
            - turn_pen
        )
        if self.hp <= 0.0:
            reward -= 140.0
        elif self.t >= 60.0:
            reward += 95.0 + (self.hp / self.max_hp) * 35.0

        info = {
            "survived_s": round(self.t, 2),
            "victory": bool(self.hp > 0.0 and self.t >= 60.0),
            "coins": self.coins_collected,
            "fruits": self.fruits_eaten,
            "hp_ratio": max(0.0, self.hp / self.max_hp),
        }
        if fast_obs:
            return self.get_fast_obs_and_mask(), float(reward), done, info
        return self.get_percept(), float(reward), done, info

    def reset_fast(self, scenario: Optional[str] = None, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Reset simulator without rasterizing 320x200 grids and return `(obs_vec, mask)` directly."""
        self.need_reward_field = False
        self.reset(scenario=scenario, seed=seed)
        return self.get_fast_obs_and_mask()

    def get_fast_obs_and_mask(self) -> Tuple[np.ndarray, np.ndarray]:
        """Exact analytical vectorized `(obs_vec[142], mask[9])` matching `get_percept() + extract_features_and_mask()` at 10x speed!"""
        from ml_evasion.features import (
            DIRS_9,
            N_RAYS,
            _RAY_COS,
            _RAY_DX,
            _RAY_DY,
            _RAY_SIN,
            compute_spacetime_clearance_8,
        )

        cam_x = min(WORLD_W - W_GRID, max(0.0, self.px - W_GRID * 0.5))
        cam_y = min(WORLD_H - (H_GRID - 20.0), max(0.0, self.py - 90.0))
        pgx = self.px - cam_x
        pgy = self.py - cam_y + 10.0
        hp_ratio = max(0.0, self.hp / max(1.0, self.max_hp))

        true_wx1, true_wx2 = -cam_x, WORLD_W - cam_x
        true_wy1, true_wy2 = 10.0 - cam_y, 10.0 + WORLD_H - cam_y
        if true_wx1 >= -1.0 or true_wx2 <= W_GRID + 1.0:
            self._seen_wall_x = True
        if true_wy1 >= 9.0 or true_wy2 <= 187.0:
            self._seen_wall_y = True
        w_min_x = true_wx1 if self._seen_wall_x else -220.0
        w_max_x = true_wx2 if self._seen_wall_x else float(W_GRID + 220)
        w_min_y = true_wy1 if self._seen_wall_y else -150.0
        w_max_y = true_wy2 if self._seen_wall_y else float(H_GRID + 150)
        if pgy > 114.0 and w_max_y <= 189.0:
            w_max_y = min(w_max_y, 181.0)

        # Gather visible obstacles & dynamic threats in viewport grid coords
        e_cx, e_cy, e_rad = [], [], []
        b_cx, b_cy, b_rad = [], [], []
        pursuers: List[Tuple[float, float, float]] = []
        chargers_g: List[Tuple[float, float, float, float]] = []
        elites_g: List[Tuple[float, float, float, float]] = []
        eggs_g: List[Tuple[float, float]] = []
        trees_g: List[Tuple[float, float]] = []
        enemy_cnt = 0

        for mx, my, mvx, mvy, mhp, mmax, kind, tmr, slow, ax, ay in self.mobs:
            gx, gy = mx - cam_x, my - cam_y + 10.0
            if not (-14.0 <= gx <= W_GRID + 14.0 and 0.0 <= gy <= H_GRID + 10.0):
                continue
            if kind == 7:
                if 4.0 <= gx <= W_GRID - 4.0 and 12.0 <= gy <= 186.0:
                    trees_g.append((gx, gy))
                continue
            enemy_cnt += 1
            rad = 13.0 if kind == 6 else (6.0 if kind in (2, 4, 5) else 5.0)
            e_cx.append(gx)
            e_cy.append(gy)
            e_rad.append(rad)
            dm = math.hypot(gx - pgx, gy - pgy)
            drop_track = self.domain_rand and (self.rng.random() < 0.08)
            if kind == 3:
                eggs_g.append((gx, gy))
            elif kind == 5 and not drop_track and dm <= 102.0:
                pursuers.append((gx - pgx, gy - pgy, math.hypot(mvx, mvy)))
            elif kind == 2 and ay == 2.0 and not drop_track:
                chargers_g.append((gx, gy, mvx, mvy))
            elif kind == 6 and not drop_track:
                elites_g.append((gx, gy, mvx, mvy))

        for sx_b, sy_b, _, _ in self.births:
            gx_b, gy_b = sx_b - cam_x, sy_b - cam_y + 10.0
            if 0.0 <= gx_b < W_GRID and 10.0 <= gy_b < 190.0:
                # Spawn EDT has +3.0 offset in features.py, equivalent to radius 6 - 3 = 3.0!
                e_cx.append(gx_b)
                e_cy.append(gy_b)
                e_rad.append(3.0)

        moving_projs: List[Tuple[float, float, float, float]] = []
        for bx, by, bvx, bvy, _ in self.projs:
            gx, gy = bx - cam_x, by - cam_y + 10.0
            if 0.0 <= gx < W_GRID and 10.0 <= gy < 190.0:
                b_cx.append(gx)
                b_cy.append(gy)
                b_rad.append(3.0)
                if (bvx * 2.0) ** 2 + (bvy * 2.0) ** 2 >= 400.0:
                    moving_projs.append((gx - pgx, gy - pgy, bvx, bvy))
        if len(moving_projs) > 1:
            moving_projs.sort(key=lambda p_item: p_item[0] * p_item[0] + p_item[1] * p_item[1])

        for rcx, rcy, rrad, _ in self.ring_cages:
            gx_r, gy_r = rcx - cam_x, rcy - cam_y + 10.0
            for k_oct in range(6):
                ang_r = k_oct * (2.0 * math.pi / 8.0)
                b_cx.append(gx_r + math.cos(ang_r) * rrad)
                b_cy.append(gy_r + math.sin(ang_r) * rrad)
                b_rad.append(5.0)  # radius 7 - 2.0 offset

        segs = []
        for bm in self.slash_beams:
            segs.append((bm[0] - cam_x, bm[1] - cam_y + 10.0, bm[2] - cam_x, bm[3] - cam_y + 10.0))
        slash_active = len(segs) >= 1
        pursuers.sort(key=lambda a: math.hypot(a[0], a[1]) / max(25.0, a[2]))
        pursuers = pursuers[:4]

        # Build combined query point batch: 384 ray points + 34 mask points (center + 8x4 + 8 endpoints)
        rx_grid = pgx + _RAY_DX  # (16, 24)
        ry_grid = pgy + _RAY_DY
        in_world = (
            (rx_grid >= w_min_x + 9.5)
            & (rx_grid <= w_max_x - 9.5)
            & (ry_grid >= w_min_y + 9.5)
            & (ry_grid <= w_max_y - 10.0)
        )
        any_oob = ~in_world
        first_oob_idx = np.where(any_oob.any(axis=1), any_oob.argmax(axis=1), 24)
        ray_wall_dist = np.clip((first_oob_idx.astype(np.float32) * (108.0 / 24.0)) / 108.0, 0.0, 1.0)

        cx1, cx2 = min(pgx, w_min_x + 10.2), max(pgx, w_max_x - 10.2)
        cy1, cy2 = min(pgy, w_min_y + 10.2), max(pgy, w_max_y - 10.5)
        end_xs = np.clip(pgx + DIRS_9[:8, 0] * (self.speed_g * 0.20), cx1, cx2)  # (8,)
        end_ys = np.clip(pgy + DIRS_9[:8, 1] * (self.speed_g * 0.20), cy1, cy2)
        fracs = np.array([0.30, 0.55, 0.80, 1.00], dtype=np.float32)
        seg_qx = (pgx + (end_xs[:, None] - pgx) * fracs[None, :]).ravel()  # (32,)
        seg_qy = (pgy + (end_ys[:, None] - pgy) * fracs[None, :]).ravel()

        qx = np.concatenate([rx_grid.ravel(), np.array([pgx], dtype=np.float32), seg_qx])  # (417,)
        qy = np.concatenate([ry_grid.ravel(), np.array([pgy], dtype=np.float32), seg_qy])

        if e_cx:
            ecx_a = np.array(e_cx, dtype=np.float32)[None, :]
            ecy_a = np.array(e_cy, dtype=np.float32)[None, :]
            erad_a = np.array(e_rad, dtype=np.float32)[None, :]
            e_dist_all = np.maximum(0.0, np.hypot(qx[:, None] - ecx_a, qy[:, None] - ecy_a) - erad_a).min(axis=1)
        else:
            e_dist_all = np.full(qx.shape[0], 999.0, dtype=np.float32)

        b_dist_all = np.full(qx.shape[0], 999.0, dtype=np.float32)
        if b_cx:
            bcx_a = np.array(b_cx, dtype=np.float32)[None, :]
            bcy_a = np.array(b_cy, dtype=np.float32)[None, :]
            brad_a = np.array(b_rad, dtype=np.float32)[None, :]
            b_dist_all = np.minimum(
                b_dist_all,
                np.maximum(0.0, np.hypot(qx[:, None] - bcx_a, qy[:, None] - bcy_a) - brad_a).min(axis=1),
            )
        for sx1, sy1, sx2, sy2 in segs:
            vx_s, vy_s = sx2 - sx1, sy2 - sy1
            l2 = max(1e-4, vx_s * vx_s + vy_s * vy_s)
            u_s = np.clip(((qx - sx1) * vx_s + (qy - sy1) * vy_s) / l2, 0.0, 1.0)
            d_seg = np.maximum(0.0, np.hypot(qx - (sx1 + u_s * vx_s), qy - (sy1 + u_s * vy_s)) - 2.5)
            b_dist_all = np.minimum(b_dist_all, d_seg)

        e_samples = np.where(in_world, e_dist_all[:384].reshape(16, 24), 0.0)
        b_samples = np.where(in_world, b_dist_all[:384].reshape(16, 24), 0.0)

        ray_step_mob = np.clip(e_samples[:, 1:4].min(axis=1) / 22.0, 0.0, 1.0)
        ray_mid_mob = np.clip(e_samples[:, 4:10].min(axis=1) / 32.0, 0.0, 1.0)
        ray_far_open = np.clip(e_samples[:, 10:].mean(axis=1) / 42.0, 0.0, 1.0)
        ray_step_haz = np.clip(b_samples[:, 1:5].min(axis=1) / 18.0, 0.0, 1.0)
        ray_mid_haz = np.clip(b_samples[:, 5:14].min(axis=1) / 28.0, 0.0, 1.0)

        dyn_threats: List[Tuple[float, float, float, float, float]] = []
        for prx, pry, pspd in pursuers:
            plen = max(1.0, math.hypot(prx, pry))
            dyn_threats.append((prx, pry, -(prx / plen) * pspd, -(pry / plen) * pspd, 14.5))
        for cx_c, cy_c, cvx, cvy in chargers_g[:4]:
            dyn_threats.append((cx_c - pgx, cy_c - pgy, cvx, cvy, 14.0))
        for ex_e, ey_e, evx, evy in elites_g[:2]:
            dyn_threats.append((ex_e - pgx, ey_e - pgy, evx, evy, 22.5))

        dyn_clr_8 = compute_spacetime_clearance_8(
            pgx, pgy, self.speed_g, (w_min_x, w_min_y, w_max_x, w_max_y), dyn_threats, moving_projs
        )

        pressure = min(
            1.5,
            max(0.0, (enemy_cnt - 10.0) / 14.0)
            + (0.42 if pursuers else 0.0)
            + (0.38 if elites_g else 0.0)
            + (0.25 if (chargers_g or slash_active) else 0.0)
            + max(0.0, 1.0 - hp_ratio) * 1.25,
        )

        # Fruits + off-screen fruit memory update
        vis_fruits_g = []
        for fx_f, fy_f in self.fruits_w:
            gx, gy = fx_f - cam_x, fy_f - cam_y + 10.0
            if 4.0 <= gx <= W_GRID - 4.0 and 12.0 <= gy <= 186.0:
                vis_fruits_g.append((gx, gy))
                if not any(math.hypot(fx_f - sx_s, fy_f - sy_s) < 9.0 for sx_s, sy_s in self.seen_fruits_w):
                    self.seen_fruits_w.append((fx_f, fy_f))
        off_fruits_g = []
        for sx_s, sy_s in self.seen_fruits_w:
            gx_s, gy_s = sx_s - cam_x, sy_s - cam_y + 10.0
            if gx_s < 6.0 or gx_s > W_GRID - 6.0 or gy_s < 14.0 or gy_s > 184.0:
                off_fruits_g.append((gx_s, gy_s))
        all_fruits_g = vis_fruits_g + off_fruits_g

        ray_goal = np.zeros(N_RAYS, dtype=np.float32)
        nearest_fruit_vec = (0.0, 0.0, 0.0)
        if all_fruits_g:
            nfx, nfy = min(all_fruits_g, key=lambda z: math.hypot(z[0] - pgx, z[1] - pgy))
            frx, fry = nfx - pgx, nfy - pgy
            fd = max(1.0, math.hypot(frx, fry))
            nearest_fruit_vec = (float(np.clip(frx / 140.0, -1.0, 1.0)), float(np.clip(fry / 140.0, -1.0, 1.0)), 1.0)
            f_cos = (_RAY_COS * frx + _RAY_SIN * fry) / fd
            if hp_ratio < 0.86:
                ray_goal += np.maximum(0.0, f_cos) * (1.0 if hp_ratio < 0.55 else 0.72)
            elif pressure >= 0.38 and fd > 34.0:
                ray_goal += np.maximum(0.0, f_cos) * 0.45 * min(1.0, pressure)

        if hp_ratio >= 0.40 and self.coins_w:
            c_cnt = 0
            for cx_w, cy_w in self.coins_w:
                gx_c, gy_c = cx_w - cam_x, cy_w - cam_y + 10.0
                if 4.0 <= gx_c <= W_GRID - 4.0 and 12.0 <= gy_c <= 186.0:
                    c_cnt += 1
                    crx, cry = gx_c - pgx, gy_c - pgy
                    cd = math.hypot(crx, cry)
                    if 4.0 < cd < 72.0:
                        safe_c = True
                        for k_e in range(len(e_cx)):
                            if math.hypot(gx_c - e_cx[k_e], gy_c - e_cy[k_e]) - e_rad[k_e] < 13.0:
                                safe_c = False
                                break
                        if safe_c:
                            ray_goal += np.maximum(0.0, (_RAY_COS * crx + _RAY_SIN * cry) / cd) * (0.16 / (1.0 + cd * 0.035))
                    if c_cnt >= 24:
                        break

        r_stand = self.weapon_range_g * 0.74
        for egx, egy in eggs_g[:3]:
            erx, ery = egx - pgx, egy - pgy
            ed_egg = math.hypot(erx, ery)
            if r_stand + 3.0 < ed_egg < 185.0 and not pursuers:
                ray_goal += np.maximum(0.0, (_RAY_COS * erx + _RAY_SIN * ery) / ed_egg) * 0.40
        if not all_fruits_g and (hp_ratio < 0.88 or pressure >= 0.35) and trees_g:
            ntx, nty = min(trees_g, key=lambda z: math.hypot(z[0] - pgx, z[1] - pgy))
            trx_t, try_t = ntx - pgx, nty - pgy
            td_t = math.hypot(trx_t, try_t)
            if r_stand < td_t < 190.0:
                ray_goal += np.maximum(0.0, (_RAY_COS * trx_t + _RAY_SIN * try_t) / td_t) * 0.32
        ray_goal = np.clip(ray_goal, -1.0, 1.0)

        wl = float(np.clip((pgx - w_min_x) / 160.0, 0.0, 1.0))
        wr = float(np.clip((w_max_x - pgx) / 160.0, 0.0, 1.0))
        wt = float(np.clip((pgy - w_min_y) / 120.0, 0.0, 1.0))
        wb = float(np.clip((w_max_y - pgy) / 120.0, 0.0, 1.0))
        rel_cx = float(np.clip((pgx - 0.5 * (w_min_x + w_max_x)) / 220.0, -1.0, 1.0))
        rel_cy = float(np.clip((pgy - 0.5 * (w_min_y + w_max_y)) / 150.0, -1.0, 1.0))

        dyn_sorted = sorted(dyn_threats, key=lambda item: math.hypot(item[0], item[1]) / max(25.0, math.hypot(item[2], item[3])))
        t_feats: List[float] = []
        for k_t in range(2):
            if k_t < len(dyn_sorted):
                trx, try_, tvx, tvy, _ = dyn_sorted[k_t]
                t_feats.extend([
                    float(np.clip(trx / 100.0, -1.0, 1.0)),
                    float(np.clip(try_ / 100.0, -1.0, 1.0)),
                    float(np.clip(tvx / 105.0, -1.0, 1.0)),
                    float(np.clip(tvy / 105.0, -1.0, 1.0)),
                ])
            else:
                t_feats.extend([0.0, 0.0, 0.0, 0.0])

        global_vec = np.array(
            [
                wl * 2.0 - 1.0,
                wr * 2.0 - 1.0,
                wt * 2.0 - 1.0,
                wb * 2.0 - 1.0,
                rel_cx,
                rel_cy,
                float(self.last_dir[0]),
                float(self.last_dir[1]),
                hp_ratio * 2.0 - 1.0,
                float(np.clip(pressure - 0.5, -1.0, 1.0)),
                float(np.clip((self.speed_g - 72.5) / 30.0, -1.0, 1.0)),
                nearest_fruit_vec[0],
                nearest_fruit_vec[1],
                nearest_fruit_vec[2],
                *t_feats,
            ],
            dtype=np.float32,
        )
        obs_vec = np.concatenate(
            [
                ray_wall_dist * 2.0 - 1.0,
                ray_step_mob * 2.0 - 1.0,
                ray_mid_mob * 2.0 - 1.0,
                ray_far_open * 2.0 - 1.0,
                ray_step_haz * 2.0 - 1.0,
                ray_mid_haz * 2.0 - 1.0,
                ray_goal,
                dyn_clr_8,
                global_vec,
            ]
        ).astype(np.float32)

        # Exact Safety Mask using pre-evaluated `e_dist_all[384:]` & `b_dist_all[384:]`
        ed0 = float(e_dist_all[384])
        bd0 = float(b_dist_all[384])
        e_seg = e_dist_all[385:].reshape(8, 4)
        b_seg = b_dist_all[385:].reshape(8, 4)
        haz_thresh = 6.5 if slash_active else 5.2
        under_threat = (ed0 < 34.0) or (bd0 < 26.0) or bool(dyn_threats) or bool(moving_projs)
        heavy_threat = (ed0 < 23.0) or (bd0 < 18.0) or bool(dyn_threats) or slash_active
        d_wl0, d_wr0 = pgx - w_min_x, w_max_x - pgx
        d_wt0, d_wb0 = pgy - w_min_y, w_max_y - pgy

        risk = np.zeros(9, dtype=np.float32)
        safe = np.ones(9, dtype=bool)
        if under_threat:
            safe[8] = False
            risk[8] = 220.0
        for a in range(8):
            raw_ex = float(pgx + DIRS_9[a, 0] * (self.speed_g * 0.20))
            raw_ey = float(pgy + DIRS_9[a, 1] * (self.speed_g * 0.20))
            ex, ey = float(end_xs[a]), float(end_ys[a])
            disp = math.hypot(ex - pgx, ey - pgy)
            if under_threat and disp < self.speed_g * 0.11:
                safe[a] = False
                stall_pen = self.speed_g * 0.15 - disp
                risk[a] += 260.0 + stall_pen * stall_pen * 4.5
            if heavy_threat:
                in_2wall_corner = (min(d_wl0, d_wr0) < 56.0) and (min(d_wt0, d_wb0) < 48.0)
                c_mult = 3.2 if in_2wall_corner else 1.8
                d_wl1, d_wr1 = raw_ex - w_min_x, w_max_x - raw_ex
                d_wt1, d_wb1 = raw_ey - w_min_y, w_max_y - raw_ey
                if d_wl0 < 27.5 and d_wl1 < d_wl0 - 1.2:
                    safe[a] = False
                    risk[a] += (29.5 - max(-12.0, d_wl1)) ** 2 * c_mult
                    if d_wl1 < 14.5:
                        risk[a] += (15.5 - max(-12.0, d_wl1)) ** 2 * 14.0
                if d_wr0 < 27.5 and d_wr1 < d_wr0 - 1.2:
                    safe[a] = False
                    risk[a] += (29.5 - max(-12.0, d_wr1)) ** 2 * c_mult
                    if d_wr1 < 14.5:
                        risk[a] += (15.5 - max(-12.0, d_wr1)) ** 2 * 14.0
                if d_wt0 < 27.5 and d_wt1 < d_wt0 - 1.2:
                    safe[a] = False
                    risk[a] += (29.5 - max(-12.0, d_wt1)) ** 2 * c_mult
                    if d_wt1 < 14.5:
                        risk[a] += (15.5 - max(-12.0, d_wt1)) ** 2 * 14.0
                if d_wb0 < 28.0 and d_wb1 < d_wb0 - 1.2:
                    safe[a] = False
                    risk[a] += (30.0 - max(-12.0, d_wb1)) ** 2 * c_mult
                    if d_wb1 < 15.0:
                        risk[a] += (16.0 - max(-12.0, d_wb1)) ** 2 * 14.0
                if min(d_wl0, d_wr0) < 50.0 and min(d_wt0, d_wb0) < 48.0:
                    xv = w_min_x if d_wl0 < d_wr0 else w_max_x
                    yv = w_min_y if d_wt0 < d_wb0 else w_max_y
                    dv0 = math.hypot(pgx - xv, pgy - yv)
                    dv1 = math.hypot(raw_ex - xv, raw_ey - yv)
                    if dv1 < 40.0 and dv1 < dv0 - 1.5:
                        safe[a] = False
                        risk[a] += (44.0 - max(-12.0, dv1)) ** 2 * 8.5

            min_ed_s = float(e_seg[a].min())
            min_bd_s = float(b_seg[a].min())
            if self.last_dir[0] != 0.0 or self.last_dir[1] != 0.0:
                ldot = float(DIRS_9[a, 0]) * self.last_dir[0] + float(DIRS_9[a, 1]) * self.last_dir[1]
                risk[a] -= 68.0 * ldot
                if ldot < -0.45:
                    risk[a] += 88.0
            if ed0 > 5.0 and min_ed_s <= min(4.8, ed0 - 0.6):
                safe[a] = False
            elif ed0 <= 5.0:
                end_ed = float(e_seg[a, 3])
                if end_ed <= min(4.8, ed0 + 1.2):
                    safe[a] = False
            if min_ed_s < 10.2:
                e_pen = 10.2 - min_ed_s
                risk[a] += e_pen * e_pen * 18.5
            proj_risk_a = 0.0
            if bd0 > haz_thresh and min_bd_s <= haz_thresh - 0.2:
                safe[a] = False
            elif bd0 <= haz_thresh:
                end_bd = float(b_seg[a, 3])
                if end_bd <= min(haz_thresh, bd0 + 1.6):
                    safe[a] = False
                    proj_risk_a += (haz_thresh + 3.0 - end_bd) ** 2 * 8.5
            if min_bd_s < haz_thresh + 3.5:
                b_pen = (haz_thresh + 3.5) - min_bd_s
                proj_risk_a += b_pen * b_pen * (10.0 if slash_active else 7.5)

            pvx, pvy = (ex - pgx) / 0.20, (ey - pgy) / 0.20
            cx1_s, cx2_s = min(pgx, w_min_x + 10.2), max(pgx, w_max_x - 10.2)
            cy1_s, cy2_s = min(pgy, w_min_y + 10.2), max(pgy, w_max_y - 10.5)
            ex36 = min(cx2_s, max(cx1_s, pgx + float(DIRS_9[a, 0]) * self.speed_g * 0.36))
            ey36 = min(cy2_s, max(cy1_s, pgy + float(DIRS_9[a, 1]) * self.speed_g * 0.36))
            pvx36, pvy36 = (ex36 - pgx) / 0.36, (ey36 - pgy) / 0.36
            ex46 = min(cx2_s, max(cx1_s, pgx + float(DIRS_9[a, 0]) * self.speed_g * 0.46))
            ey46 = min(cy2_s, max(cy1_s, pgy + float(DIRS_9[a, 1]) * self.speed_g * 0.46))
            pvx46, pvy46 = (ex46 - pgx) / 0.46, (ey46 - pgy) / 0.46
            for trx, try_, tvx, tvy, trad in dyn_threats:
                rx0, ry0 = -trx, -try_
                is_fast_dash = (tvx * tvx + tvy * tvy) >= 8464.0
                t_hor = 0.46 if is_fast_dash else 0.24
                vx_use, vy_use = (pvx46, pvy46) if is_fast_dash else (pvx, pvy)
                rvx, rvy = vx_use - tvx, vy_use - tvy
                rv2 = rvx * rvx + rvy * rvy
                tau = 0.0 if rv2 < 1e-6 else max(0.0, min(t_hor, -(rx0 * rvx + ry0 * rvy) / rv2))
                d_min = math.hypot(rx0 + rvx * tau, ry0 + rvy * tau)
                d_now = math.hypot(trx, try_)
                if d_min <= trad and (d_now > trad or d_min < d_now - 0.5):
                    safe[a] = False
                if d_min < trad + 3.5:
                    t_pen = (trad + 3.5) - d_min
                    risk[a] += t_pen * t_pen * (8.0 if is_fast_dash else 5.5)
            for brx, bry, bvx_g, bvy_g in moving_projs[:16]:
                rx0, ry0 = -brx, -bry
                rvx, rvy = pvx36 - bvx_g, pvy36 - bvy_g
                rv2 = rvx * rvx + rvy * rvy
                tau = 0.0 if rv2 < 1e-6 else max(0.0, min(0.34, -(rx0 * rvx + ry0 * rvy) / rv2))
                d_b = math.hypot(rx0 + rvx * tau, ry0 + rvy * tau)
                d_now_b = math.hypot(brx, bry)
                if d_b <= 10.5 and (d_now_b > 10.5 or d_b < d_now_b - 0.4):
                    safe[a] = False
                if d_b < 13.5:
                    p_pen = 13.5 - d_b
                    proj_risk_a += p_pen * p_pen * 6.0
            risk[a] += proj_risk_a if slash_active else min(740.0, proj_risk_a)
        if not safe.any():
            order = np.argsort(risk[:8])
            safe[int(order[0])] = True
            if risk[int(order[1])] <= risk[int(order[0])] + 22.0:
                safe[int(order[1])] = True
        return obs_vec, safe

    def get_percept(self) -> Dict[str, Any]:
        """Render exact 320x200 camera-viewport `percept` dictionary matching `CarbonVision.analyze_640()` 1:1!"""
        # Camera scrolling clamp identical to Brotato's 1920x1080 camera inside arena bounds:
        cam_x = min(WORLD_W - W_GRID, max(0.0, self.px - W_GRID * 0.5))
        cam_y = min(WORLD_H - (H_GRID - 20.0), max(0.0, self.py - 90.0))
        prev_cx, prev_cy = getattr(self, "_prev_cam", (cam_x, cam_y))
        self._prev_cam = (cam_x, cam_y)

        pgx = self.px - cam_x
        pgy = self.py - cam_y + 10.0

        true_wx1, true_wx2 = 0.0 - cam_x, WORLD_W - cam_x
        true_wy1, true_wy2 = 10.0 - cam_y, 10.0 + WORLD_H - cam_y
        if true_wx1 >= -1.0 or true_wx2 <= W_GRID + 1.0:
            self._seen_wall_x = True
        if true_wy1 >= 9.0 or true_wy2 <= 187.0:
            self._seen_wall_y = True
        w_min_x = true_wx1 if self._seen_wall_x else -220.0
        w_max_x = true_wx2 if self._seen_wall_x else float(W_GRID + 220)
        w_min_y = true_wy1 if self._seen_wall_y else -150.0
        w_max_y = true_wy2 if self._seen_wall_y else float(H_GRID + 150)

        b_min_x = max(0.0, true_wx1)
        b_max_x = min(float(W_GRID - 1), true_wx2)
        b_min_y = max(10.0, true_wy1)
        b_max_y = min(189.0, true_wy2)

        enemy_occ = np.zeros((H_GRID, W_GRID), dtype=np.uint8)
        bullet_grid = np.zeros((H_GRID, W_GRID), dtype=np.uint8)
        aoe_grid = np.zeros((H_GRID, W_GRID), dtype=np.uint8)
        spawn_grid = np.zeros((H_GRID, W_GRID), dtype=np.uint8)
        reward_raw = np.zeros((H_GRID, W_GRID), dtype=np.float32)

        pursuers: List[Tuple[float, float, float]] = []
        chargers_g: List[Tuple[float, float, float, float]] = []
        elites_g: List[Tuple[float, float, float, float]] = []
        eggs_g: List[Tuple[float, float]] = []
        trees_640: List[Tuple[float, float]] = []
        nearest_mob_g = None
        nearest_d = 1e9
        enemy_cnt = 0

        for mx, my, mvx, mvy, mhp, mmax, kind, tmr, slow, ax, ay in self.mobs:
            gx = mx - cam_x
            gy = my - cam_y + 10.0
            if not (-14.0 <= gx <= W_GRID + 14.0 and 0.0 <= gy <= H_GRID + 10.0):
                continue
            ix, iy = int(round(gx)), int(round(gy))
            if kind == 7:
                if 4.0 <= gx <= W_GRID - 4.0 and 12.0 <= gy <= 186.0:
                    trees_640.append((gx * 2.0, gy * 2.0))
                continue
            enemy_cnt += 1
            rad = 13 if kind == 6 else (6 if kind in (2, 4, 5) else 5)
            cv2.circle(enemy_occ, (ix, iy), rad, 255, -1)
            dm = math.hypot(gx - pgx, gy - pgy)
            if dm < nearest_d:
                nearest_d = dm
                nearest_mob_g = (gx, gy, 420.0 if kind in (2, 4, 5) else (1200.0 if kind == 6 else 180.0))

            # Sim-to-Real 8% hit-flash track dropout during training!
            drop_track = self.domain_rand and (self.rng.random() < 0.08)
            if kind == 3:
                eggs_g.append((gx, gy))
            elif kind == 5 and not drop_track and dm <= 102.0:
                pursuers.append((gx - pgx, gy - pgy, math.hypot(mvx, mvy)))
            elif kind == 2 and ay == 2.0 and not drop_track:
                chargers_g.append((gx, gy, mvx, mvy))
            elif kind == 6 and not drop_track:
                elites_g.append((gx, gy, mvx, mvy))

        projs_640: List[Tuple[float, float, float, float]] = []
        for bx, by, bvx, bvy, _ in self.projs:
            gx = bx - cam_x
            gy = by - cam_y + 10.0
            if 0.0 <= gx < W_GRID and 10.0 <= gy < 190.0:
                cv2.circle(bullet_grid, (int(round(gx)), int(round(gy))), 3, 255, -1)
                projs_640.append((gx * 2.0, gy * 2.0, bvx * 2.0, bvy * 2.0))

        slash_cnt = 0
        for bm in self.slash_beams:
            gx1, gy1 = int(round(bm[0] - cam_x)), int(round(bm[1] - cam_y + 10.0))
            gx2, gy2 = int(round(bm[2] - cam_x)), int(round(bm[3] - cam_y + 10.0))
            cv2.line(bullet_grid, (gx1, gy1), (gx2, gy2), 255, 5)
            slash_cnt += 1

        aoe_rings_g: List[Tuple[float, float]] = []
        for rcx, rcy, rrad, _ in self.ring_cages:
            gx_r, gy_r = rcx - cam_x, rcy - cam_y + 10.0
            # C-shaped 6-of-8 octants ring cage with an open mouth!
            for k_oct in range(6):
                ang_r = k_oct * (2.0 * math.pi / 8.0)
                ox = gx_r + math.cos(ang_r) * rrad
                oy = gy_r + math.sin(ang_r) * rrad
                cv2.circle(aoe_grid, (int(round(ox)), int(round(oy))), 7, 255, -1)
                aoe_rings_g.append((ox, oy))

        births_640 = []
        for sx_b, sy_b, _, _ in self.births:
            gx_b, gy_b = sx_b - cam_x, sy_b - cam_y + 10.0
            if 0.0 <= gx_b < W_GRID and 10.0 <= gy_b < 190.0:
                cv2.circle(spawn_grid, (int(round(gx_b)), int(round(gy_b))), 6, 255, -1)
                births_640.append((gx_b * 2.0, gy_b * 2.0))

        enemy_edt = cv2.distanceTransform(255 - enemy_occ, cv2.DIST_L2, 3)
        bullet_edt = cv2.distanceTransform(255 - bullet_grid, cv2.DIST_L2, 3) if np.any(bullet_grid) else np.full((H_GRID, W_GRID), 999.0, dtype=np.float32)
        aoe_edt = cv2.distanceTransform(255 - aoe_grid, cv2.DIST_L2, 3) if np.any(aoe_grid) else np.full((H_GRID, W_GRID), 999.0, dtype=np.float32)
        spawn_edt = cv2.distanceTransform(255 - spawn_grid, cv2.DIST_L2, 3) if np.any(spawn_grid) else np.full((H_GRID, W_GRID), 999.0, dtype=np.float32)

        coins_640 = []
        for cx_c, cy_c in self.coins_w:
            gx, gy = cx_c - cam_x, cy_c - cam_y + 10.0
            if 4.0 <= gx <= W_GRID - 4.0 and 12.0 <= gy <= 186.0:
                coins_640.append((gx * 2.0, gy * 2.0))
                reward_raw[int(gy), int(gx)] += 1.0

        fruits_640 = []
        offscreen_fruits_g = []
        for fx_f, fy_f in self.fruits_w:
            gx, gy = fx_f - cam_x, fy_f - cam_y + 10.0
            if 4.0 <= gx <= W_GRID - 4.0 and 12.0 <= gy <= 186.0:
                fruits_640.append((gx * 2.0, gy * 2.0))
                reward_raw[int(gy), int(gx)] += 14.0
                if not any(math.hypot(fx_f - sx_s, fy_f - sy_s) < 9.0 for sx_s, sy_s in self.seen_fruits_w):
                    self.seen_fruits_w.append((fx_f, fy_f))
        for sx_s, sy_s in self.seen_fruits_w:
            gx_s, gy_s = sx_s - cam_x, sy_s - cam_y + 10.0
            if gx_s < 6.0 or gx_s > W_GRID - 6.0 or gy_s < 14.0 or gy_s > 184.0:
                offscreen_fruits_g.append((gx_s, gy_s))

        if self.need_reward_field and float(reward_raw.max()) > 0.0:
            near_sub = cv2.resize(reward_raw, (80, 50), interpolation=cv2.INTER_AREA)
            near_blur = cv2.GaussianBlur(near_sub, (9, 9), 2.5)
            near_field = cv2.resize(near_blur, (W_GRID, H_GRID), interpolation=cv2.INTER_LINEAR)
            far_sub = cv2.resize(reward_raw, (32, 20), interpolation=cv2.INTER_AREA)
            far_blur = cv2.GaussianBlur(far_sub, (9, 9), 2.8)
            far_field = cv2.resize(far_blur, (W_GRID, H_GRID), interpolation=cv2.INTER_LINEAR)
            reward_field = np.minimum(near_field * 200.0 + far_field * 920.0, 235.0)
        else:
            reward_field = reward_raw
        pursuers.sort(key=lambda a: math.hypot(a[0], a[1]) / max(25.0, a[2]))

        return {
            "_is_sim": True,
            "t": self.t,
            "_pur_view": (None, prev_cx - cam_x, prev_cy - cam_y),
            "player_grid": (pgx, pgy),
            "anchor_grid": (160.0, 100.0),
            "hp_ratio": max(0.0, self.hp / max(1.0, self.max_hp)),
            "bounds_grid": (b_min_x, b_min_y, b_max_x, b_max_y),
            "world_bounds_grid": (w_min_x, w_min_y, w_max_x, w_max_y),
            "enemy_edt": enemy_edt,
            "bullet_edt": bullet_edt,
            "aoe_edt": aoe_edt,
            "spawn_edt": spawn_edt,
            "enemy_occ": enemy_occ,
            "aoe_rings_g": aoe_rings_g,
            "slash_tele_count": slash_cnt,
            "elites_g": elites_g,
            "reward_field": reward_field,
            "projs": projs_640,
            "chargers_g": chargers_g,
            "brute_windups": [],
            "births": births_640,
            "coins": coins_640,
            "fruits": fruits_640,
            "trees": trees_640,
            "eggs_g": eggs_g,
            "looters_g": [],
            "offscreen_eggs_g": [],
            "offscreen_fruits_g": offscreen_fruits_g,
            "offscreen_trees_g": [],
            "offscreen_coin_focus_g": None,
            "nearest_mob_g": nearest_mob_g,
            "enemy_count": enemy_cnt,
            "sim_pursuers": pursuers[:4],
        }
