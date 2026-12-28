import genesis as gs
from genesis.utils.geom import quat_to_xyz, transform_by_quat, inv_quat, transform_quat_by_quat, quat_to_R
import math
import os
from pathlib import Path
import torch

def gs_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


class Sbr1Env:
        
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False,  rendered_envs_idx=list(range(1)),eval_mode=False,):
        self.eval_mode = eval_mode  # フラグをインスタンス変数として保持
        self.num_envs = num_envs
        self.num_obs = obs_cfg["num_obs"]
        self.num_privileged_obs = None
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]
        self.device = gs.device

        self.simulate_action_latency = True  # there is a 1 step latency on real robot
        self.dt = 0.02  # control frequency on real robot is 50hz
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)

        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg

        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_scales = reward_cfg["reward_scales"]

        # create scene
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            viewer_options=gs.options.ViewerOptions(
                max_FPS=int(0.5 / self.dt),
                camera_pos=(1.0, 4.0, 0.3),
                camera_lookat=(1.0, 0.0, 0.3),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=rendered_envs_idx),
            rigid_options=gs.options.RigidOptions(
                dt=self.dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
                # enable_self_collision=True,
            ),
            show_viewer=show_viewer,
        )

        # add ground
        self.ground = self.scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))

        # add robot
        self.base_init_pos = torch.tensor(self.env_cfg["base_init_pos"], device=self.device)
        self.base_init_quat = torch.tensor(self.env_cfg["base_init_quat"], device=self.device)
        self.inv_base_init_quat = inv_quat(self.base_init_quat)
        this_file = Path(__file__).resolve() # genesis_tools/scripts/sbr1_locomotion/sbr1_env.py
        pkg_root = this_file.parents[2] # genesis_tools/
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file=pkg_root / "models" / "sample_bipedal_robot" / "sbr1.urdf",
                pos=self.base_init_pos.cpu().numpy(),
                quat=self.base_init_quat.cpu().numpy(),
            ),
        )

        # t_sbr1_env.py の __init__ 内、self.scene.build() の直前に追記
        if eval_mode:
            self.cam = self.scene.add_camera(
                res=(1280, 960),
                pos=(2.5, -2.5, 1.5),
                lookat=(0.0, 0.0, 0.8),
                fov=40,
                GUI=False,
            )

        # この下に元の self.scene.build(...) がある
        
        # build
        self.scene.build(n_envs=num_envs)

        # names to indices
        self.motor_dofs = [self.robot.get_joint(name).dof_idx_local for name in self.env_cfg["joint_names"]]

        # PD control parameters
        self.robot.set_dofs_kp([kp * rate for kp, rate in zip([self.env_cfg["kp"]] * self.num_actions, self.env_cfg["pdgain_rate"])], self.motor_dofs)
        self.robot.set_dofs_kv([kd * rate for kd, rate in zip([self.env_cfg["kd"]] * self.num_actions, self.env_cfg["pdgain_rate"])], self.motor_dofs)

        # prepare reward functions and multiply reward scales by dt
        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            # 単発イベント報酬（milestone や termination）には dt を掛けない
            if name not in ["milestone", "termination"]:
                self.reward_scales[name] *= self.dt
            # self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

        # initialize buffers
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.feet_pos = torch.zeros((self.num_envs, 2, 3), device=self.device, dtype=gs.tc_float)
        self.feet_quat = torch.zeros((self.num_envs, 2, 4), device=self.device, dtype=gs.tc_float)
        self.feet_lin_vel = torch.zeros((self.num_envs, 2, 3), device=self.device, dtype=gs.tc_float)
        self.feet_ang_vel = torch.zeros((self.num_envs, 2, 3), device=self.device, dtype=gs.tc_float)
        self.feet_contact_force = torch.zeros((self.num_envs, 2, 3), device=self.device, dtype=gs.tc_float)
        self.feet_contacts = torch.zeros((self.num_envs, 2), device=self.device)
        self.feet_last_contacts = torch.zeros((self.num_envs, 2), device=self.device)
        self.feet_air_time = torch.zeros((self.num_envs, 2), device=self.device, dtype=gs.tc_float)
        self.projected_gravity = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=gs.tc_float).repeat(
            self.num_envs, 1
        )
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=gs.tc_float)
        self.rew_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.reset_buf = torch.ones((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.episode_length_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.commands = torch.zeros((self.num_envs, self.num_commands), device=self.device, dtype=gs.tc_float)
        self.commands_scale = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]],
            device=self.device,
            dtype=gs.tc_float,
        )
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=gs.tc_float)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.default_dof_pos = torch.tensor(
            [self.env_cfg["default_joint_angles"][name] for name in self.env_cfg["joint_names"]],
            device=self.device,
            dtype=gs.tc_float,
        )
        self.extras = dict()  # extra information for logging
        self.extras["observations"] = dict()

        self.obs_scales_pos = torch.tensor(self.obs_scales["pos"], device=self.device, dtype=gs.tc_float)
        self.feet_init_pos_y = torch.tensor([0.125, -0.125], device=self.device, dtype=gs.tc_float)
        self.base_lin_vel_x_th = torch.ones((self.num_envs, 1), device=self.device, dtype=gs.tc_float) * 1.5

        self.max_velocities_x = torch.zeros(self.num_envs, device=self.device)
        self.sum_velocities_x = torch.zeros(self.num_envs, device=self.device)
        self.episode_lengths_s = torch.zeros(self.num_envs, device=self.device)
        self.step_counts = torch.zeros(self.num_envs, device=self.device)
        self.start_pos_x = torch.zeros(self.num_envs, device=self.device)
        # --- __init__ のバッファ初期化部分（self.rew_buf などの近く）に追加 ---
        self.max_milestone_step = torch.zeros((self.num_envs,), device=self.device, dtype=torch.int32)

    def _resample_commands(self, envs_idx):
        if self.eval_mode:
        # 評価時は目標速度を 0（または固定値）に設定
            self.commands[envs_idx, 0] = 0.0  # vx
            self.commands[envs_idx, 1] = 0.0  # vy
            self.commands[envs_idx, 2] = 0.0  # wz
            return
        self.commands[envs_idx, 0] = gs_rand_float(*self.command_cfg["lin_vel_x_range"], (len(envs_idx),), self.device)
        self.commands[envs_idx, 1] = gs_rand_float(*self.command_cfg["lin_vel_y_range"], (len(envs_idx),), self.device)
        self.commands[envs_idx, 2] = gs_rand_float(*self.command_cfg["ang_vel_range"], (len(envs_idx),), self.device)

    def step(self, actions):
            self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
            exec_actions = self.last_actions if self.simulate_action_latency else self.actions
            target_dof_pos = exec_actions * self.env_cfg["action_scale"] + self.default_dof_pos
            self.robot.control_dofs_position(target_dof_pos, self.motor_dofs)
            self.scene.step()

            # update buffers
            self.episode_length_buf += 1
            self.base_pos[:] = self.robot.get_pos()
            self.base_quat[:] = self.robot.get_quat()
            self.base_euler = quat_to_xyz(
                transform_quat_by_quat(torch.ones_like(self.base_quat) * self.inv_base_init_quat, self.base_quat),
                rpy=True,
                degrees=True,
            )
            inv_base_quat = inv_quat(self.base_quat)
            self.base_lin_vel[:] = transform_by_quat(self.robot.get_vel(), inv_base_quat)
            self.base_ang_vel[:] = transform_by_quat(self.robot.get_ang(), inv_base_quat)
            self.feet_pos[:] = self.robot.get_links_pos()[:, [11, 12], :]
            self.feet_quat[:] = self.robot.get_links_quat()[:, [11, 12], :]
            self.feet_lin_vel[:] = self.robot.get_links_vel()[:, [11, 12], :]
            self.feet_ang_vel[:] = self.robot.get_links_ang()[:, [11, 12], :]
            self.feet_contact_force[:] = self.robot.get_links_net_contact_force()[:, [11, 12], :]
            self.projected_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
            self.dof_pos[:] = self.robot.get_dofs_position(self.motor_dofs)
            self.dof_vel[:] = self.robot.get_dofs_velocity(self.motor_dofs)

            # 毎ステップの走行データを蓄積
            current_vel_x = self.base_lin_vel[:, 0]  # 現在のX軸前進速度
            self.max_velocities_x = torch.maximum(self.max_velocities_x, current_vel_x)
            self.sum_velocities_x += current_vel_x
            self.episode_lengths_s += self.dt
            self.step_counts += 1.0

            # resample commands
            envs_idx = (
                (self.episode_length_buf % int(self.env_cfg["resampling_time_s"] / self.dt) == 0)
                .nonzero(as_tuple=False)
                .flatten()
            )
            self._resample_commands(envs_idx)

            # compute observations
            self.obs_buf = torch.cat(
                [
                    self.base_ang_vel * self.obs_scales["ang_vel"],  # 3
                    self.projected_gravity,  # 3
                    self.commands * self.commands_scale,  # 3
                    (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],  # 12
                    self.dof_vel * self.obs_scales["dof_vel"],  # 12
                    self.actions,  # 12
                    self.base_pos * self.obs_scales_pos,  # 3
                ],
                axis=-1,
            )

            # check termination and reset
            self.reset_buf = self.episode_length_buf > self.max_episode_length
            self.reset_buf |= torch.abs(self.base_euler[:, 1]) > self.env_cfg["termination_if_pitch_greater_than"]
            self.reset_buf |= torch.abs(self.base_euler[:, 0]) > self.env_cfg["termination_if_roll_greater_than"]

            time_out_idx = (self.episode_length_buf > self.max_episode_length).nonzero(as_tuple=False).flatten()
            self.extras["time_outs"] = torch.zeros_like(self.reset_buf, device=self.device, dtype=gs.tc_float)
            self.extras["time_outs"][time_out_idx] = 1.0

            # リセット対象環境の抽出と reset_idx の実行
            reset_env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
            self.reset_idx(reset_env_ids)

            # compute reward
            self.rew_buf[:] = 0.0
            for name, reward_func in self.reward_functions.items():
                rew = reward_func() * self.reward_scales[name]
                self.rew_buf += rew
                self.episode_sums[name] += rew

            self.last_actions[:] = self.actions[:]
            self.last_dof_vel[:] = self.dof_vel[:]

            self.extras["observations"]["critic"] = self.obs_buf
            return self.obs_buf, self.rew_buf, self.reset_buf, self.extras

    def get_observations(self):
        self.extras["observations"]["critic"] = self.obs_buf
        return self.obs_buf, self.extras

    def get_privileged_observations(self):
        return None


    def reset_idx(self, envs_idx):
            
            # 1. リセット直前のデータ（最終X座標・完走フラグ）をクリア前に退避
            last_pos_x = self.base_pos[envs_idx, 0].clone()
            completed_mask = self.episode_length_buf[envs_idx] >= self.max_episode_length
            fallen_mask = ~completed_mask

            # reset dofs
            self.dof_pos[envs_idx] = self.default_dof_pos
            self.dof_vel[envs_idx] = 0.0
            self.robot.set_dofs_position(
                position=self.dof_pos[envs_idx],
                dofs_idx_local=self.motor_dofs,
                zero_velocity=True,
                envs_idx=envs_idx,
            )

            # reset base
            self.base_pos[envs_idx] = self.base_init_pos
            self.base_quat[envs_idx] = self.base_init_quat.reshape(1, -1)
            self.robot.set_pos(self.base_pos[envs_idx], zero_velocity=True, envs_idx=envs_idx)
            self.robot.set_quat(self.base_quat[envs_idx], zero_velocity=True, envs_idx=envs_idx)
            self.base_lin_vel[envs_idx] = 0
            self.base_ang_vel[envs_idx] = 0
            self.robot.zero_all_dofs_velocity(envs_idx)

            # reset buffers
            self.last_actions[envs_idx] = 0.0
            self.last_dof_vel[envs_idx] = 0.0
            self.episode_length_buf[envs_idx] = 0
            self.reset_buf[envs_idx] = True

            # randomization
            if not self.eval_mode:
                self.randomize_friction()
                self.randomize_pd_gains(67, 150, 20, 45)
                self.randomize_armature()

            # fill extras
            self.extras["episode"] = {}
            
            # 報酬の集計
            for key in self.episode_sums.keys():
                self.extras["episode"]["rew_" + key] = (
                    torch.mean(self.episode_sums[key][envs_idx]).item() / self.env_cfg["episode_length_s"]
                )
                self.episode_sums[key][envs_idx] = 0.0

            # TensorBoard用メトリクス集計
            traveled_distance = last_pos_x - self.start_pos_x[envs_idx]
            avg_vel_x = self.sum_velocities_x[envs_idx] / torch.clamp(self.step_counts[envs_idx], min=1.0)

            if fallen_mask.any():
                fall_time = self.episode_lengths_s[envs_idx[fallen_mask]].mean().item()
            else:
                fall_time = 0.0

            self.extras["episode"]["Performance/max_lin_vel_x"] = self.max_velocities_x[envs_idx].mean().item()
            self.extras["episode"]["Performance/avg_lin_vel_x"] = avg_vel_x.mean().item()
            self.extras["episode"]["Performance/final_distance_x"] = traveled_distance.mean().item()

            self.extras["episode"]["Stability/survival_time_s"] = self.episode_lengths_s[envs_idx].mean().item()
            self.extras["episode"]["Stability/completion_rate"] = completed_mask.float().mean().item() * 100.0
            self.extras["episode"]["Stability/fall_time_s"] = fall_time

            self._resample_commands(envs_idx)

            # リセットされた環境のバッファ初期化
            self.max_velocities_x[envs_idx] = 0.0
            self.sum_velocities_x[envs_idx] = 0.0
            self.episode_lengths_s[envs_idx] = 0.0
            self.step_counts[envs_idx] = 0.0
            self.start_pos_x[envs_idx] = self.base_pos[envs_idx, 0]
            self.max_milestone_step[envs_idx] = 0
            # print(f"Reset triggered! Friction: {self.friction if hasattr(self, 'friction') else 'N/A'}")

    def reset(self):
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        return self.obs_buf, None

    # ------------ reward functions----------------
    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error / self.reward_cfg["tracking_sigma"])

    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_similar_to_default(self):
        # Penalize joint poses far away from default pose
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)

    def _reward_base_y(self):
        # Penalize base height away from target
        return torch.square(self.base_pos[:, 1])

    def _reward_base_orientation(self):
        R = quat_to_R(
            transform_quat_by_quat(torch.ones_like(self.base_quat) * self.inv_base_init_quat, self.base_quat)
        )
        return (R[:, 2, 2])

    def _reward_feet_y(self):
        # return torch.sum(torch.square(self.feet_pos[:, :, 1] - self.feet_init_pos_y), dim=1)
        return torch.sum(torch.abs(self.feet_pos[:, :, 1] - self.feet_init_pos_y) > 0.05, dim=1)

    def _reward_forward_vel(self):
        # self.base_lin_vel はロボットのローカル座標系での速度 [x, y, z]
        # x方向（インデックス0）が前進方向なので、それをそのまま返す
        return self.base_lin_vel[:, 0]

    def _reward_milestone(self):
        # スタート地点からの前進距離 (m)
        dist_x = self.base_pos[:, 0] - self.start_pos_x
        # 0.5mごとに 1, 2, 3... とカウント（後ろに下がった場合は 0）
        current_gate = torch.clamp(torch.floor(dist_x / 0.5).to(torch.int32), min=0)
        # 今回新しく通過したゲート数（通常は 0 か 1）
        newly_passed = torch.clamp(current_gate - self.max_milestone_step, min=0)
        # 最高到達ゲート記録を更新
        self.max_milestone_step = torch.maximum(self.max_milestone_step, current_gate)
        # このステップでリセットされたばかりの環境（初期位置に戻った直後）は除外する
        newly_passed = newly_passed * (~self.reset_buf).to(torch.int32)
        return newly_passed.to(gs.tc_float)

    # ------------ randomization ----------------
    def randomize_link_properties(self):
        # scale mass of links
        mass_scale = 0.9 + 0.2 * torch.rand((self.robot.n_links,), device=self.device)  # 0.9〜1.1
        self.robot.set_links_inertial_mass(mass_scale)

    def randomize_com_shift(self):
        # shift COM positions
        num_links = self.robot.n_links
        link_indices = list(range(num_links))
        com_shift = 0.01 * torch.randn((self.num_envs, num_links, 3), device=self.device)  # +-0.01m=+-10mm
        self.robot.set_COM_shift(com_shift, link_indices)

    def randomize_friction(self):
        # frictions between the ground and robots
        # friction = 0.5 + torch.rand(1).item() # 0.5~1.5
        friction = 0.2 + 1.6*torch.rand(1).item() # 0.2~1.8

        self.robot.set_friction(friction)
        self.ground.set_friction(friction)

    def randomize_pd_gains(self, kp_min=18.0, kp_max=30.0, kv_min=0.7, kv_max=1.5):
        # # pd gains of the joint control
        # num_dofs = self.robot.n_dofs
        # kp_min, kp_max = 18.0, 30.0
        # kv_min, kv_max = 0.7, 1.2
        kp = (torch.rand(self.num_actions, device=self.device) * (kp_max - kp_min) + kp_min) * torch.tensor(self.env_cfg["pdgain_rate"], device=self.device)
        kv = (torch.rand(self.num_actions, device=self.device) * (kv_max - kv_min) + kv_min) * torch.tensor(self.env_cfg["pdgain_rate"], device=self.device)
        self.robot.set_dofs_kp(kp, self.motor_dofs)
        self.robot.set_dofs_kv(kv, self.motor_dofs)

    def randomize_armature(self):
        # joint's rotor inertia
        armature_min, armature_max = 0.01, 0.15
        armature = torch.rand(self.robot.n_dofs, device=self.device) * (armature_max - armature_min) + armature_min
        self.robot.set_dofs_armature(armature)