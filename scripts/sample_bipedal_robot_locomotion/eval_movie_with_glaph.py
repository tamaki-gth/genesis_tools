#!/usr/bin/env python3
"""Run a trained Sbr1 policy and save a time-synchronized detail plot/movie.

Place next to eval_by_genesis.py, sbr1_env.py and sbr1_train.py.
The timestamps intentionally match eval_by_genesis.py: the first post-step
sample is labelled 0.00 s. No CSV is used as an input.
"""
import argparse
import csv
import re
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def quat_to_euler_deg(quat_wxyz):
    w, x, y, z = quat_wxyz
    roll = np.arctan2(2 * (w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1., 1.))
    yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.degrees([roll, pitch, yaw])


def contact_intervals(t, force, dt, threshold):
    """[first contact sample, first subsequent non-contact sample)."""
    mask = np.asarray(force) > threshold
    changes = np.diff(np.r_[False, mask, False].astype(int))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return [(t[a], t[b] if b < len(t) else t[-1] + dt)
            for a, b in zip(starts, ends)]


def draw_graphs(axes, history, dt, threshold):
    """The original five panels + foot position relative to estimated CoM."""
    def col(key):
        return np.array([row[key] for row in history])

    t = col("time_s")
    left_fz, right_fz = col("left_fz"), col("right_fz")
    for ax in axes:
        for force, color in [(left_fz, "tab:blue"), (right_fz, "tab:red")]:
            for begin, end in contact_intervals(t, force, dt, threshold):
                ax.axvspan(begin, end, color=color, alpha=0.12, lw=0, zorder=0)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.set_xlim(t[0], t[-1])

    axes[0].plot(t, left_fz, color="tab:blue", lw=1.4, label="Left Foot Fz")
    axes[0].plot(t, right_fz, color="tab:red", lw=1.4, label="Right Foot Fz")
    axes[0].set_ylabel("Vertical GRF\nFz [N]")

    axes[1].axhline(0., color="gray", lw=.9, ls=":")
    axes[1].plot(t, col("left_fx"), color="tab:blue", lw=1.4, label="Left Foot Fx")
    axes[1].plot(t, col("right_fx"), color="tab:red", lw=1.4, label="Right Foot Fx")
    axes[1].set_ylabel("Fore-Aft GRF\nFx [N]")

    axes[2].plot(t, col("com_vx"), color="tab:green", lw=1.6, label="CoM vx (Forward)")
    axes[2].plot(t, col("cmd_vx"), color="black", lw=1.2, ls="--", label="Target cmd_vx")
    axes[2].plot(t, col("com_vz"), color="tab:cyan", lw=1.2, alpha=.85, label="CoM vz (Vertical)")
    axes[2].set_ylabel("CoM Velocity\n[m/s]")

    axes[3].axhline(0., color="gray", lw=.9, ls=":")
    axes[3].plot(t, col("pitch_deg"), color="tab:purple", lw=1.5, label="Trunk Pitch (+: Forward Lean)")
    axes[3].set_ylabel("Trunk Pitch\n[deg]")

    axes[4].plot(t, col("com_x"), color="tab:brown", lw=1.2, ls="--", label="CoM x (Forward)")
    axes[4].set_ylabel("CoM X Position\n[m]")

    axes[5].axhline(0., color="gray", lw=.9, ls=":")
    axes[5].plot(t, col("left_foot_x") - col("com_x"), color="tab:blue", lw=1.4, label="Left Foot - CoM")
    axes[5].plot(t, col("right_foot_x") - col("com_x"), color="tab:red", lw=1.4, label="Right Foot - CoM")
    axes[5].set_ylabel("Relative Foot X\n[m]")
    axes[5].set_xlabel("Time [s]")

    for ax in axes:
        ax.legend(loc="upper right", fontsize=8, framealpha=.85)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    return t


def contact_legend(fig, threshold, **kwargs):
    fig.legend(handles=[
        Patch(facecolor="tab:blue", alpha=.23, label=f"Left contact (Fz > {threshold:g} N)"),
        Patch(facecolor="tab:red", alpha=.23, label=f"Right contact (Fz > {threshold:g} N)")
    ], ncol=2, frameon=False, fontsize=9, **kwargs)


def save_plot(history, save_dir, dt, threshold):
    fig, axes = plt.subplots(6, 1, figsize=(12, 15), sharex=True)
    t = draw_graphs(axes, history, dt, threshold)
    fig.suptitle(f"Whole-Body Locomotion Analysis (Time-Synced) / {t[0]:.2f}-{t[-1]:.2f} s", fontsize=14)
    contact_legend(fig, threshold, loc="upper center", bbox_to_anchor=(.5, .958))
    fig.tight_layout(rect=(0, 0, 1, .93))
    path = save_dir / "acceleration_detail.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved: {path}")


def make_movie_figure(history, frames, dt, threshold, joint_mode=False):
    # A single canvas: original side-view camera at left; time-series at right.
    # No cropping of the robot image. 1920 x 1088 (multiples of 16).
    fig = plt.figure(figsize=(19.2, 10.88), dpi=100, facecolor="white")
    gs = fig.add_gridspec(6, 2, width_ratios=[1, 1.25],
                         left=.025, right=.985, bottom=.065, top=.91,
                         wspace=.18, hspace=.20)
    video_ax = fig.add_subplot(gs[:, 0])
    video_ax.axis("off")
    image = video_ax.imshow(frames[0], interpolation="nearest", aspect="equal")
    stamp = video_ax.set_title("", fontsize=17, pad=12)
    axes = []
    for i in range(6):
        axes.append(fig.add_subplot(gs[i, 1], sharex=axes[0] if axes else None))
    t = (draw_joint_graphs if joint_mode else draw_graphs)(axes, history, dt, threshold)
    fig.suptitle("Joint Dynamics Analysis (Time-Synced)" if joint_mode else "Whole-Body Locomotion Analysis (Time-Synced)", fontsize=17, y=.985)
    contact_legend(fig, threshold, loc="upper right", bbox_to_anchor=(.985, .958))
    cursor = [ax.axvline(t[0], color="black", lw=2, zorder=20) for ax in axes]
    return fig, image, stamp, cursor, t


def save_sync_movies(history, frames, save_dir, dt, threshold, slow_ratio, joint_mode=False):
    import imageio.v2 as imageio
    if len(history) != len(frames):
        raise RuntimeError("Frame/data count mismatch: cannot synchronize.")
    fig, image, stamp, cursor, t = make_movie_figure(history, frames, dt, threshold, joint_mode)
    fps = max(1, round(1 / dt))
    # Repeat each measured frame at a standard playback FPS. No invented samples.
    slow_fps = 25
    prefix = "joint_sync" if joint_mode else "acceleration_sync"
    normal_path = save_dir / f"{prefix}_normal.mp4"
    slow_path = save_dir / f"{prefix}_slow_{slow_ratio:g}x.mp4"
    writer_args = dict(codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=16)
    try:
        with imageio.get_writer(str(normal_path), fps=fps, **writer_args) as normal, \
             imageio.get_writer(str(slow_path), fps=slow_fps, **writer_args) as slow:
            for i, time_s in enumerate(t):
                image.set_data(frames[i])
                stamp.set_text(f"Time = {time_s:.2f} s")
                for line in cursor:
                    line.set_xdata([time_s, time_s])
                fig.canvas.draw()
                rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
                normal.append_data(rgb)
                repeats = round((i+1)*dt*slow_fps/slow_ratio) - round(i*dt*slow_fps/slow_ratio)
                for _ in range(repeats):
                    slow.append_data(rgb)
                if i % 10 == 0 or i == len(t) - 1:
                    print(f"Rendering synchronized movie: {i+1}/{len(t)}", flush=True)
    finally:
        plt.close(fig)
    print(f"Saved: {normal_path}")
    print(f"Saved: {slow_path}")


def draw_grf_x(scene, pos, grf, scale):
    fx = grf[0]
    if abs(fx) > .5:
        scene.draw_debug_arrow(pos=pos, vec=np.array([fx*scale, 0., 0.]),
                               radius=.014, color=(1., .2, .2, .95))



JOINTS = [(side, joint) for side in ("left", "right") for joint in ("hip", "knee", "ankle")]


def as_array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    return value[0] if value.ndim == 2 else value


class JointReader:
    """Name-based identification; never silently use an unrelated joint."""
    def __init__(self, env):
        self.env = env
        self.robot = env.robot
        names = getattr(env, "dof_names", None)
        if names is None:
            names = env.env_cfg.get("dof_names", env.env_cfg.get("joint_names", []))
        self.env_names = list(names) if names is not None else []
        candidates = list(dict.fromkeys(self.env_names + [
            str(j.name) for j in getattr(self.robot, "joints", []) if hasattr(j, "name")]))
        self.names = []
        for side, joint in JOINTS:
            def matches(n):
                tokens = re.split(r"[^a-z0-9]+", n.lower())
                return (side in tokens or side[0] in tokens) and joint in tokens and (
                    ("pitch" in tokens) or (joint == "knee" and "roll" not in tokens and "yaw" not in tokens))
            found = [n for n in candidates if matches(n)]
            exact = [n for n in found if "pitch" in n.lower()]
            if exact:
                found = exact
            if len(found) != 1:
                raise RuntimeError(f"Cannot uniquely identify {side} {joint} pitch: {found}. "
                                   f"Available names: {candidates}")
            self.names.append(found[0])
        self.local_ids = []
        for n in self.names:
            j = self.robot.get_joint(n)
            idx = getattr(j, "dof_idx_local", None)
            if idx is None:
                idx = getattr(j, "dofs_idx_local", None)
            if idx is None:
                self.local_ids = None
                break
            idx = np.asarray(idx).reshape(-1)
            if len(idx) != 1:
                raise RuntimeError(f"{n}: expected one DOF, got {idx}")
            self.local_ids.append(int(idx[0]))
        self.env_ids = ([self.env_names.index(n) for n in self.names]
                        if all(n in self.env_names for n in self.names) else None)
        self.torque_source = None
        print("Joint mapping:")
        for key, name in zip(JOINTS, self.names):
            print(" ", key, "=>", name)
        # Verify the fields before entering the rollout.
        self.sample()

    def read_robot(self, method):
        if self.local_ids is None or not hasattr(self.robot, method):
            return None
        try:
            value = as_array(getattr(self.robot, method)(dofs_idx_local=self.local_ids))
            if value.shape == (6,):
                return value.astype(float)
        except (TypeError, AttributeError, RuntimeError, ValueError) as e:
            # Some Genesis releases use a positional argument.
            try:
                value = as_array(getattr(self.robot, method)(self.local_ids))
                if value.shape == (6,):
                    return value.astype(float)
            except (TypeError, AttributeError, RuntimeError, ValueError):
                pass
        return None

    def read_env(self, field):
        if self.env_ids is not None and hasattr(self.env, field):
            value = as_array(getattr(self.env, field))
            if value.ndim == 1 and len(value) == len(self.env_names):
                return value[self.env_ids].astype(float)
        return None

    def sample(self):
        q = self.read_robot("get_dofs_position")
        dq = self.read_robot("get_dofs_velocity")
        if q is None: q = self.read_env("dof_pos")
        if dq is None: dq = self.read_env("dof_vel")
        if q is None or dq is None:
            raise RuntimeError("Cannot read verified joint positions/velocities. Check DOF names and indices.")
        tau = self.read_robot("get_dofs_control_force")
        source = "Genesis get_dofs_control_force"
        if tau is None:
            tau = self.read_env("torques")
            source = "env.torques (environment-reported torque; check implementation)"
        if tau is None:
            tau = np.full(6, np.nan)
            source = "unavailable (NaN; no fabricated PD estimate)"
        if self.torque_source != source:
            self.torque_source = source
            print("Torque source:", source)
        out = {}
        for i, (side, joint) in enumerate(JOINTS):
            k = f"{side}_{joint}"
            out[f"{k}_angle_deg"] = np.degrees(q[i])
            out[f"{k}_omega_rad_s"] = dq[i]
            out[f"{k}_torque_nm"] = tau[i]
            out[f"{k}_power_w"] = tau[i]*dq[i]
        return out


def draw_joint_graphs(axes, history, dt, threshold):
    def col(key):
        return np.asarray([row[key] for row in history], dtype=float)
    t = col("time_s")
    for ax in axes:
        for side, color in [("left", "tab:blue"), ("right", "tab:red")]:
            for a,b in contact_intervals(t,col(side+"_fz"),dt,threshold):
                ax.axvspan(a,b,color=color,alpha=.12,lw=0,zorder=0)
        ax.grid(True,ls="--",alpha=.6)
        ax.set_xlim(t[0],t[-1])
        ax.axhline(0,color="gray",lw=.8,ls=":")
    axes[0].plot(t,col("left_fx"),color="tab:blue",label="Left Foot Fx")
    axes[0].plot(t,col("right_fx"),color="tab:red",label="Right Foot Fx")
    axes[0].set_ylabel("Fore-Aft GRF\n[N]")
    axes[1].plot(t,col("com_vx"),color="tab:green",label="CoM vx")
    axes[1].set_ylabel("Forward Velocity\n[m/s]")
    for ax, metric, ylabel in zip(axes[2:],
            ("angle_deg","omega_rad_s","torque_nm","power_w"),
            ("Joint Angle\n[deg]","Angular Velocity\n[rad/s]","Control Torque\n[Nm]","Joint Power\n[W]")):
        for side, color in [("left","tab:blue"),("right","tab:red")]:
            for joint, ls in [("hip","-"),("knee","--"),("ankle",":")]:
                values = col(f"{side}_{joint}_{metric}")
                ax.plot(t,values,color=color,ls=ls,lw=1.6,label=f"{side[0].upper()} {joint}")
        ax.set_ylabel(ylabel)
        if metric in ("torque_nm","power_w") and not any(np.isfinite(line.get_ydata()).any() for line in ax.lines[1:]):
            ax.text(.5,.5,"Torque unavailable",transform=ax.transAxes,ha="center")
    for i, ax in enumerate(axes):
        ax.legend(loc="upper right",fontsize=8,ncol=3 if i>=2 else 1,framealpha=.85)
        if i<5: ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Time [s]")
    return t


def save_joint_plot(history, save_dir, dt, threshold):
    fig,axes=plt.subplots(6,1,figsize=(12,15),sharex=True)
    t=draw_joint_graphs(axes,history,dt,threshold)
    fig.suptitle(f"Joint Dynamics Analysis / {t[0]:.2f}-{t[-1]:.2f} s",fontsize=14)
    contact_legend(fig,threshold,loc="upper center",bbox_to_anchor=(.5,.958))
    fig.tight_layout(rect=(0,0,1,.93))
    path=save_dir/"joint_detail.png"
    fig.savefig(path,dpi=300)
    plt.close(fig)
    print(f"Saved: {path}")


def save_measurements(history, save_dir, dt, threshold, torque_source):
    # Output only. All data were recorded from the actual policy rollout.
    path=save_dir/"joint_timeseries.csv"
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    (save_dir/"torque_source.txt").write_text(torque_source+"\n",encoding="utf-8")
    t=np.array([h["time_s"] for h in history])
    results=[]
    for side in ("left","right"):
        fz=np.array([h[f"{side}_fz"] for h in history])
        for a,b in contact_intervals(t,fz,dt,threshold):
            idx=np.where((t>=a-1e-8)&(t<b-1e-8))[0]
            fx=np.array([history[i][f"{side}_fx"] for i in idx])
            row=dict(side=side,start_s=round(a,4),end_s=round(b,4),
                truncated=bool(idx[0]==0 or idx[-1]==len(t)-1),
                propulsion_ns=np.maximum(fx,0).sum()*dt,
                braking_ns=np.minimum(fx,0).sum()*dt,net_ns=fx.sum()*dt)
            for joint in ("hip","knee","ankle"):
                pw=np.array([history[i][f"{side}_{joint}_power_w"] for i in idx])
                row[f"{joint}_positive_work_j"]=np.maximum(pw,0).sum()*dt
                row[f"{joint}_negative_work_j"]=np.minimum(pw,0).sum()*dt
            results.append(row)
    if results:
        results.sort(key=lambda r:r["start_s"])
        with (save_dir/"stance_summary.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(results[0]))
            writer.writeheader(); writer.writerows(results)
    print(f"Saved: {path} and stance summary (if contact found)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model_path", default="~/logs/sbr1_locomotion/auto_sat_trial_8/model_19600.pt")
    parser.add_argument("--start", type=float, default=2.76)
    parser.add_argument("--end", type=float, default=3.48)
    parser.add_argument("--contact-threshold", type=float, default=10.)
    parser.add_argument("--slow_ratio", "--slow-ratio", type=float, default=.05)
    parser.add_argument("--save-dir", default=None)
    args = parser.parse_args()
    if not (0 <= args.start < args.end and 0 < args.slow_ratio <= 1 and args.contact_threshold >= 0):
        parser.error("Require 0 <= start < end, 0 < slow_ratio <= 1, contact-threshold >= 0.")
    model_path = Path(args.model_path).expanduser().resolve()
    if not model_path.is_file():
        parser.error(f"Model not found: {model_path}")

    # Same inference configuration/imports as the supplied eval_by_genesis.py.
    import torch
    import genesis as gs
    from sbr1_env import Sbr1Env
    from sbr1_train import get_cfgs, get_train_cfg
    from rsl_rl.runners import OnPolicyRunner

    gs.init(logging_level="warning")
    env_cfg, obs_cfg, reward_cfg, command_cfg = get_cfgs()
    train_cfg = get_train_cfg(max_iterations=1)
    env = Sbr1Env(num_envs=1, env_cfg=env_cfg, obs_cfg=obs_cfg,
                  reward_cfg=reward_cfg, command_cfg=command_cfg,
                  show_viewer=True, eval_mode=True)
    runner = OnPolicyRunner(env, train_cfg, log_dir=None, device=gs.device)
    print(f"Loading model: {model_path}", flush=True)
    runner.load(str(model_path))
    policy = runner.get_inference_policy(device=gs.device)

    dt = float(env.dt)
    first = max(0, math.ceil(args.start / dt - 1e-7))
    last = math.floor(args.end / dt + 1e-7)
    if last <= first:
        raise ValueError("Analysis interval must contain at least two simulation samples.")
    save_dir = (Path(args.save_dir).expanduser() if args.save_dir else
                model_path.parent / f"{model_path.stem}_joint_sync_{first*dt:.2f}-{last*dt:.2f}s")
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {save_dir.resolve()}", flush=True)

    cam = getattr(env, "cam", None)
    if cam is None:
        raise RuntimeError("env.cam not found. Use the same camera-equipped environment as eval_by_genesis.py.")
    try:
        cam.detach()
    except Exception:
        pass
    left, right = 11, 12  # Same ankle_roll link indices as supplied evaluator.
    masses = np.array([getattr(link, "mass", getattr(link, "inertial_mass", 0.))
                       for link in env.robot.links], dtype=float)
    mass = masses.sum()
    if mass <= 0:
        raise RuntimeError("Invalid total link mass. Check the model link masses.")
    print(f"Mass = {mass:.2f} kg, dt = {dt:.4f} s; foot indices: {left}, {right}")
    obs, _ = env.reset()
    joint_reader = JointReader(env)
    history, frames = [], []
    scale = .015

    with torch.no_grad():
        for step in range(last + 1):
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            time_s = step * dt  # preserve the original evaluator's time convention
            if bool(dones[0]):
                raise RuntimeError(f"Episode reset at {time_s:.2f} s before finishing the interval. "
                                   "No reset frames or other episodes were mixed into the plot.")
            if step < first:
                continue  # warm-up by inference, without rendering/saving

            forces = env.robot.get_links_net_contact_force()[0].cpu().numpy()
            lf, rf = forces[left], forces[right]
            links_pos = env.robot.get_links_pos()[0].cpu().numpy()
            lpos, rpos = links_pos[left], links_pos[right]
            com_pos = (links_pos * masses[:, None]).sum(axis=0) / mass
            if hasattr(env.robot, "get_links_vel"):
                links_vel = env.robot.get_links_vel()[0].cpu().numpy()
                com_vel = (links_vel * masses[:, None]).sum(axis=0) / mass
            elif hasattr(env.robot, "get_vel"):
                com_vel = env.robot.get_vel()[0].cpu().numpy()
            else:
                com_vel = env.base_lin_vel[0].cpu().numpy()
            pitch = quat_to_euler_deg(env.base_quat[0].cpu().numpy())[1]
            cmd_vx = env.commands[0].cpu().numpy()[0]

            # Same red horizontal GRF arrows / yellow net horizontal force
            # (acceleration times mass) arrow as the original evaluator.
            env.scene.clear_debug_objects()
            draw_grf_x(env.scene, lpos, lf, scale)
            draw_grf_x(env.scene, rpos, rf, scale)
            net_fx = float(lf[0] + rf[0])
            if abs(net_fx / mass) > .1:
                env.scene.draw_debug_arrow(pos=com_pos, vec=np.array([net_fx*scale, 0., 0.]),
                                           radius=.018, color=(1., .9, .1, .95))

            # Original ground-horizontal, side-view, body-following camera.
            pos = env.base_pos[0].cpu().numpy()
            cam.set_pose(pos=np.array([pos[0], pos[1]-2.5, .75]),
                         lookat=np.array([pos[0], pos[1], .75]), up=(0., 0., 1.))
            rendered = cam.render()
            rgb = rendered[0] if isinstance(rendered, tuple) else rendered
            if rgb is None:
                raise RuntimeError(f"Camera returned no frame at {time_s:.2f} s.")
            if hasattr(rgb, "cpu"):
                rgb = rgb.cpu().numpy()
            rgb = np.asarray(rgb)
            if rgb.ndim != 3 or rgb.shape[-1] not in (3, 4):
                raise RuntimeError(f"Unexpected RGB frame shape: {rgb.shape}")
            if np.issubdtype(rgb.dtype, np.floating) and rgb.max() <= 1.0:
                rgb = rgb * 255
            frames.append(np.clip(rgb[..., :3], 0, 255).astype(np.uint8).copy())
            history.append(dict(time_s=time_s, com_x=float(com_pos[0]),
                com_vx=float(com_vel[0]), com_vz=float(com_vel[2]), cmd_vx=float(cmd_vx),
                pitch_deg=float(pitch), left_foot_x=float(lpos[0]), right_foot_x=float(rpos[0]),
                left_fz=float(lf[2]), right_fz=float(rf[2]), left_fx=float(lf[0]), right_fx=float(rf[0])))
            history[-1].update(joint_reader.sample())
            print(f"t={time_s:.2f} s | vx={com_vel[0]:.2f} m/s | "
                  f"Pitch={pitch:.1f} deg | L_Fz={lf[2]:.1f} N | R_Fz={rf[2]:.1f} N", flush=True)

    print(f"Captured {len(frames)} frames ({history[0]['time_s']:.2f}-{history[-1]['time_s']:.2f} s).")
    save_plot(history, save_dir, dt, args.contact_threshold)
    save_joint_plot(history, save_dir, dt, args.contact_threshold)
    save_measurements(history, save_dir, dt, args.contact_threshold, joint_reader.torque_source)
    save_sync_movies(history, frames, save_dir, dt, args.contact_threshold, args.slow_ratio)
    save_sync_movies(history, frames, save_dir, dt, args.contact_threshold, args.slow_ratio, joint_mode=True)
    print("Done.")


if __name__ == "__main__":
    main()
