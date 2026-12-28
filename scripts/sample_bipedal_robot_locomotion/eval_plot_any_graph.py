#!/usr/bin/env python3
"""Sbr1 policy inference -> configurable synchronized slow-motion movie + plots.

Place next to sbr1_env.py, sbr1_train.py and eval_by_genesis.py.
Always loads a .pt checkpoint and rolls out from reset; CSV is output only.
Timestamp convention: first post-step sample is 0.00 s (legacy evaluator).
"""
import argparse
import csv
import importlib
import json
import math
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ================================================================
# EDIT HERE: one dict per panel. Add/remove/reorder freely.
# Each series: (CSV column, legend label, color, line style)
# {side} in column/label is replaced by --side (left/right).
# For a derived signal, add it in derive_signals() or EXTRA_SAMPLE().
# No plotting or rendering changes are needed when adding panels.
# ================================================================
PLOTS = [
    # 1. 進行方向床反力
    {
        "ylabel": "Forward GRF [N]",
        "zero": True,
        "series": [
            ("left_fx", "Left Fx", "tab:blue", "-"),
            ("right_fx", "Right Fx", "tab:red", "-"),
        ],
    },

    # 2. 脚長変化速度
    {
        "ylabel": "Leg Extension [m/s]",
        "zero": True,
        "series": [
            ("{side}_leg_rdot_m_s",
             "Leg extension velocity", "tab:green", "-"),
        ],
    },

    # 3. 進行方向速度の分解
    {
        "ylabel": "Forward Velocity [m/s]",
        "zero": True,
        "series": [
            ("{side}_vx_extension",
             "Extension", "tab:green", "-"),
            ("{side}_vx_rotation",
             "Rotation", "tab:blue", "-"),
            ("{side}_vx_relative",
             "Total relative velocity", "black", "--"),
        ],
    },

    # 4. 進行方向加速度の分解
    {
        "ylabel": "Forward Acceleration [m/s²]",
        "zero": True,
        "series": [
            ("{side}_ax_extension",
             "Extension", "tab:green", "-"),
            ("{side}_ax_coupling",
             "Coupling", "tab:orange", "-"),
            ("{side}_ax_rotation",
             "Rotation", "tab:blue", "-"),
            ("{side}_ax_centripetal",
             "Centripetal", "tab:purple", "-"),
            ("{side}_ax_relative_fd",
             "Total relative acceleration", "black", "--"),
        ],
    },

    # 5. 胴体のピッチ角
    {
        "ylabel": "Trunk Pitch [deg]",
        "zero": True,
        "series": [
            ("pitch_deg", "Trunk pitch", "tab:purple", "-"),
        ],
    },
]
def EXTRA_SAMPLE(env):
    """Add custom scalar observations here; return {column_name: float}.
    Example: return {"my_signal": float(env.base_pos[0, 2].item())}
    Called after every inference step, before rendering.
    """
    return {}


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


def arr(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def resolve_link(robot, explicit, side, kind):
    """Return index into get_links_pos() order and label, with no guessed index."""
    names = [str(link.name) for link in robot.links]
    if explicit is not None:
        if explicit in names:
            return names.index(explicit), explicit
        if explicit.isdigit() and 0 <= int(explicit) < len(names):
            idx = int(explicit)
            return idx, names[idx]
        raise ValueError(f"Unknown {side} {kind} link {explicit!r}. Available: {names}")
    candidates = []
    for i, name in enumerate(names):
        tokens = set(re.split(r"[^a-z0-9]+", name.lower()))
        correct_side = side in tokens or side[0] in tokens
        if kind == "foot":
            match = {"ankle", "roll"} <= tokens
        else:
            match = {"hip", "pitch"} <= tokens
        if correct_side and match:
            candidates.append(i)
    if len(candidates) == 1:
        idx = candidates[0]
        return idx, names[idx]
    if kind == "hip":
        # Deliberately use the measured base reference rather than an arbitrary
        # hip link. The metadata/plot title discloses this alternative.
        print(f"WARNING: {side} hip link not unique: {[names[i] for i in candidates]}. "
              f"Using base_pos as the pelvis proxy; specify --{side}-hip-link to override.")
        return None, "base_pos (pelvis proxy)"
    raise ValueError(f"Cannot identify {side} foot link uniquely. "
                     f"Set --{side}-foot-link by name/index. Available: {names}")


def derive_signals(data):
    """Sagittal-plane (world x,z) geometry, both feet independently.

    Foot link origin is NOT the actual ground CoP; hip link origin is a
    kinematic reference point, not guaranteed to be anatomical joint center.
    All velocity terms use finite differences of positions on the same grid.
    The two relative velocity terms are an exact kinematic identity using
    sampled relative x,z velocities; not a force or causal torque breakdown.
    """
    t = data["time_s"]
    if len(t) < 3 or not np.all(np.diff(t) > 0):
        raise ValueError("Need >= 3 strictly increasing samples to differentiate.")
    grad = lambda y: np.gradient(y, t, edge_order=2)
    data["net_fx"] = data["left_fx"] + data["right_fx"]
    data["com_ax_fd"] = grad(data["com_vx"])
    for side in ("left", "right"):
        k = side + "_"
        hx, hz = data[k+"hip_x"], data[k+"hip_z"]
        fx, fz = data[k+"foot_x"], data[k+"foot_z"]
        x, z = hx-fx, hz-fz
        xd, zd = grad(x), grad(z)
        r = np.hypot(x, z)
        if np.any(r < 1e-6):
            raise ValueError(f"Degenerate {side} leg length, verify link mapping.")
        theta = np.arctan2(x, z)
        # derivatives from cartesian velocity, robust near +/-pi wrap
        rd = (x*xd + z*zd)/r
        td = (z*xd - x*zd)/(r*r)
        sn, cs = x/r, z/r
        # 床反力を脚軸方向・脚軸垂直方向に分解
        Fx = data[k + "fx"]
        Fz = data[k + "fz"]

        Fr = Fx * sn + Fz * cs
        Ftheta = Fx * cs - Fz * sn

        # 各方向の力の前方成分
        data[k + "force_radial_n"] = Fr
        data[k + "force_tangential_n"] = Ftheta

        data[k + "fx_radial_n"] = Fr * sn
        data[k + "fx_tangential_n"] = Ftheta * cs

        # 分解の確認
        data[k + "fx_reconstructed_n"] = (
            Fr * sn + Ftheta * cs
        )
        extension, rotation = rd*sn, r*td*cs
        fv, hv = grad(fx), grad(hx)
        rdd, tdd = grad(rd), grad(td)
        a_ext, a_coup = rdd*sn, 2*rd*td*cs
        a_rot, a_centr = r*tdd*cs, -r*td*td*sn
        values = {
            "leg_dx_m": x, "leg_dz_m": z,
            "leg_r_m": r, "leg_theta_deg": np.degrees(theta),
            "leg_rdot_m_s": rd, "leg_theta_dot_rad_s": td,
            "vx_extension": extension, "vx_rotation": rotation,
            "vx_relative": extension + rotation,
            "vx_relative_fd": xd, "foot_vx_fd": fv,
            "hip_vx_fd": hv, "vx_reconstructed": extension+rotation+fv,
            "vx_residual": hv-(extension+rotation+fv),
            "ax_extension": a_ext, "ax_coupling": a_coup,
            "ax_rotation": a_rot, "ax_centripetal": a_centr,
            "ax_relative_reconstructed": a_ext+a_coup+a_rot+a_centr,
            "ax_relative_fd": grad(xd), "hip_ax_fd": grad(hv),
            "foot_ax_fd": grad(fv),
        }
        values["ax_reconstructed"] = values["ax_relative_reconstructed"] + values["foot_ax_fd"]
        values["ax_residual"] = values["hip_ax_fd"] - values["ax_reconstructed"]
        data.update({k+name: val for name, val in values.items()})
    return data


def intervals(t, mask, dt):
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return [(t[a], t[b] if b < len(t) else t[-1]+dt)
            for a,b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def plot_config(side, data):
    if not PLOTS:
        raise ValueError("PLOTS must contain at least one panel.")
    result = []
    for panel in PLOTS:
        entry = dict(panel)
        new_series = []
        for key, label, color, linestyle in panel["series"]:
            key, label = key.format(side=side), label.format(side=side)
            if key not in data:
                raise KeyError(f"PLOTS column {key!r} not available. "
                               f"Available columns: {', '.join(data)}")
            new_series.append((key, label, color, linestyle))
        if not new_series:
            raise ValueError("Each PLOTS panel needs at least one series.")
        entry["series"] = new_series
        result.append(entry)
    return result


def figure(data, panels, dt, threshold, side, reference, frames=None):
    """Make a static right-hand stack, optionally with the movie on the left.
    Canvas grows with panel count so the plots stay readable.
    """
    n = len(panels)
    movie = frames is not None
    height = max(720, math.ceil((n*155+130)/16)*16)
    width = 1920 if movie else 1200
    fig = plt.figure(figsize=(width/100, height/100), dpi=100, facecolor="white")
    gs = fig.add_gridspec(n, 2 if movie else 1,
        width_ratios=[1, 1.3] if movie else [1],
        left=.025 if movie else .14, right=.98, bottom=max(.055,55/height),
        top=1-85/height, wspace=.19, hspace=.23)
    if movie:
        vax = fig.add_subplot(gs[:,0])
        vax.axis("off")
        img = vax.imshow(frames[0], interpolation="nearest", aspect="equal")
        stamp = vax.set_title("", fontsize=16, pad=14)
    else:
        img = stamp = None
    t = data["time_s"]
    colors = {"left": "tab:blue", "right": "tab:red"}
    contact = {s: data[s+"_fz"] > threshold for s in colors}
    propulsion = contact[side] & (data[side+"_fx"] > 0)
    axes, cursors = [], []
    for i,panel in enumerate(panels):
        ax = fig.add_subplot(gs[i,1 if movie else 0], sharex=axes[0] if axes else None)
        axes.append(ax)
        for s,color in colors.items():
            for a,b in intervals(t,contact[s],dt):
                ax.axvspan(a,b,color=color,alpha=.10,lw=0,zorder=0)
        for a,b in intervals(t,propulsion,dt):
            ax.axvspan(a,b,color="tab:green",alpha=.15,lw=0,zorder=0)
        if panel.get("zero",False):
            ax.axhline(0,color="gray",lw=.8,ls=":")
        for key,label,color,ls in panel["series"]:
            ax.plot(t,data[key],label=label,color=color,ls=ls,lw=1.6)
        ax.set_ylabel(panel["ylabel"],fontsize=10)
        if panel.get("ylim") is not None:
            ax.set_ylim(*panel["ylim"])
        ax.grid(True,ls="--",alpha=.45)
        ax.set_xlim(t[0],t[-1])
        ax.legend(loc="upper right",fontsize=8,framealpha=.85,ncol=min(2,len(panel["series"])))
        if i != n-1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Time [s]")
        if movie:
            cursors.append(ax.axvline(t[0],color="black",lw=1.8,zorder=20))
    title=f"Locomotion analysis / {side} reference: {reference}"
    fig.suptitle(title,fontsize=13,y=1-12/height)
    fig.legend(handles=[
        Patch(facecolor="tab:blue",alpha=.2,label=f"Left contact (Fz > {threshold:g} N)"),
        Patch(facecolor="tab:red",alpha=.2,label="Right contact"),
        Patch(facecolor="tab:green",alpha=.3,label=f"{side.capitalize()} propulsion (contact & Fx > 0)"),
    ],loc="upper right" if movie else "upper center",bbox_to_anchor=(.98 if movie else .5,1-35/height),fontsize=9,ncol=3,frameon=False)
    return fig,img,stamp,cursors


def write_movie(path, data, frames, panels, dt, threshold, side, reference, ratio):
    import imageio.v2 as imageio
    if len(frames) != len(data["time_s"]):
        raise RuntimeError("Frame/sample count mismatch.")
    fig,img,stamp,cursors = figure(data,panels,dt,threshold,side,reference,frames)
    fps=25
    try:
        with imageio.get_writer(str(path),fps=fps,codec="libx264",quality=8,
                                pixelformat="yuv420p",macro_block_size=16) as writer:
            for i,t in enumerate(data["time_s"]):
                img.set_data(frames[i])
                stamp.set_text(f"Time = {t:.2f} s   |   {ratio:g}x speed")
                for c in cursors:
                    c.set_xdata([t,t])
                fig.canvas.draw()
                rgb=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()
                # Repeat actual simulation frames; no artificial interpolation.
                repeats=round((i+1)*dt*fps/ratio)-round(i*dt*fps/ratio)
                for _ in range(repeats):
                    writer.append_data(rgb)
                if i%10==0 or i==len(frames)-1:
                    print(f"Movie {i+1}/{len(frames)}",flush=True)
    finally:
        plt.close(fig)


def phase_summary(data, side, dt, threshold, save_dir):
    """Separate contiguous measured contact + Fx>0 intervals.
    Terms integrate to relative displacement, not impulse. Fx integrates to impulse.
    """
    t=data["time_s"]; k=side+"_"
    rows=[]
    for a,b in intervals(t,(data[k+"fz"]>threshold)&(data[k+"fx"]>0),dt):
        mask=(t>=a-1e-8)&(t<b-1e-8)
        vals=lambda col: data[col][mask]
        rows.append(dict(side=side,start_s=a,end_exclusive_s=b,
            samples=int(mask.sum()),truncated_at_window_edge=bool(mask[0] or mask[-1]),
            propulsion_impulse_ns=float(vals(k+"fx").sum()*dt),
            extension_dx_m=float(vals(k+"vx_extension").sum()*dt),
            rotation_dx_m=float(vals(k+"vx_rotation").sum()*dt),
            foot_dx_m=float(vals(k+"foot_vx_fd").sum()*dt),
            reconstructed_hip_dx_m=float(vals(k+"vx_reconstructed").sum()*dt),
            direct_hip_dx_m=float(vals(k+"hip_vx_fd").sum()*dt)))
    if rows:
        with (save_dir/"propulsion_summary.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m","--model_path",required=True,help="checkpoint .pt")
    parser.add_argument("--start",type=float,default=2.76)
    parser.add_argument("--end",type=float,default=3.48)
    parser.add_argument("--side",choices=("left","right"),default="left")
    parser.add_argument("--slow-ratio","--slow_ratio",type=float,default=.05)
    parser.add_argument("--contact-threshold",type=float,default=10.)
    parser.add_argument("--save-dir",default=None)
    parser.add_argument("--env-module",default="sbr1_env")
    parser.add_argument("--train-module",default="sbr1_train")
    parser.add_argument("--skip-joints",action="store_true",help="Skip joint readings (PLOTS must not use joint fields)")
    parser.add_argument("--no-video",action="store_true",help="Plot and CSV only")
    for side in ("left","right"):
        for kind in ("foot","hip"):
            parser.add_argument(f"--{side}-{kind}-link",help="Exact link name or local index")
    args=parser.parse_args()
    if not (0<=args.start<args.end and 0<args.slow_ratio<=1 and args.contact_threshold>=0):
        parser.error("Require 0 <= start < end, 0 < slow-ratio <= 1, contact-threshold >= 0.")
    model=Path(args.model_path).expanduser().resolve()
    if not model.is_file():
        parser.error(f"Model not found: {model}")
    if not args.no_video:
        import imageio.v2  # fail before expensive rollout when missing
    import torch
    import genesis as gs
    from rsl_rl.runners import OnPolicyRunner
    Sbr1Env=importlib.import_module(args.env_module).Sbr1Env
    train=importlib.import_module(args.train_module)
    gs.init(logging_level="warning")
    env_cfg,obs_cfg,reward_cfg,command_cfg=train.get_cfgs()
    env=Sbr1Env(num_envs=1,env_cfg=env_cfg,obs_cfg=obs_cfg,
               reward_cfg=reward_cfg,command_cfg=command_cfg,
               show_viewer=True,eval_mode=True)
    runner=OnPolicyRunner(env,train.get_train_cfg(max_iterations=1),log_dir=None,device=gs.device)
    print(f"Loading checkpoint: {model}",flush=True)
    runner.load(str(model))
    policy=runner.get_inference_policy(device=gs.device)
    dt=float(env.dt)
    first=max(0,math.ceil(args.start/dt-1e-7))
    last=math.floor(args.end/dt+1e-7)
    if last-first<1:
        parser.error("Requested window must include >= 2 samples")
    save_dir=(Path(args.save_dir).expanduser() if args.save_dir else
              model.parent/f"{model.stem}_flex_sync_{first*dt:.2f}-{last*dt:.2f}s_{args.side}")
    save_dir.mkdir(parents=True,exist_ok=True)
    robot=env.robot
    refs={}
    for side in ("left","right"):
        for kind in ("foot","hip"):
            refs[side+"_"+kind]=resolve_link(robot,getattr(args,side+"_"+kind+"_link"),side,kind)
            print(side,kind,refs[side+"_"+kind])
    masses=np.array([getattr(link,"mass",getattr(link,"inertial_mass",0.)) for link in robot.links],dtype=float)
    mass=masses.sum()
    if mass<=0: raise RuntimeError("Cannot determine link masses.")
    cam=getattr(env,"cam",None)
    if not args.no_video and cam is None:
        raise RuntimeError("env.cam missing; use original camera-equipped environment.")
    if cam is not None:
        try: cam.detach()
        except Exception: pass
    obs,_=env.reset()
    joint_reader=None if args.skip_joints else JointReader(env)
    history,frames=[],[]
    # Warm up from reset. Collect one sample before and after displayed window
    # for centered derivatives. Never mix samples after a reset.
    with torch.no_grad():
        for step in range(last+2):
            actions=policy(obs)
            obs,_,dones,_=env.step(actions)
            ts=step*dt
            if bool(dones[0]):
                if step>last: break
                raise RuntimeError(f"Episode reset at {ts:.2f} s; use an earlier end time.")
            if step<max(0,first-1): continue
            pos=arr(robot.get_links_pos())[0]
            forces=arr(robot.get_links_net_contact_force())[0]
            base=arr(env.base_pos)[0]
            com=(pos*masses[:,None]).sum(axis=0)/mass
            if hasattr(robot,"get_links_vel"):
                com_vel=(arr(robot.get_links_vel())[0]*masses[:,None]).sum(axis=0)/mass
            elif hasattr(robot,"get_vel"):
                com_vel=arr(robot.get_vel())[0]
            else:
                com_vel=arr(env.base_lin_vel)[0]
            row=dict(time_s=ts,com_x=float(com[0]),com_y=float(com[1]),com_z=float(com[2]),
                     com_vx=float(com_vel[0]),com_vz=float(com_vel[2]),
                     cmd_vx=float(arr(env.commands)[0,0]))
            w,x,y,z=arr(env.base_quat)[0]
            row["pitch_deg"]=float(np.degrees(np.arcsin(np.clip(2*(w*y-z*x),-1,1))))
            for side in ("left","right"):
                fi,_=refs[side+"_foot"]; hi,_=refs[side+"_hip"]
                foot=pos[fi]; hip=base if hi is None else pos[hi]
                for k,v in (("foot",foot),("hip",hip)):
                    for j,axis in enumerate("xyz"): row[f"{side}_{k}_{axis}"]=float(v[j])
                for j,axis in enumerate("xyz"): row[f"{side}_f{axis}"]=float(forces[fi,j])
            if joint_reader: row.update(joint_reader.sample())
            extra=EXTRA_SAMPLE(env)
            if set(extra)&set(row): raise ValueError("EXTRA_SAMPLE may not overwrite existing columns")
            row.update({k:float(v) for k,v in extra.items()})
            history.append(row)
            if not(first<=step<=last): continue
            if not args.no_video:
                env.scene.clear_debug_objects()
                for side in ("left","right"):
                    fi,_=refs[side+"_foot"]; fx=forces[fi,0]
                    if abs(fx)>.5:
                        env.scene.draw_debug_arrow(pos=pos[fi],vec=np.array([fx*.015,0,0]),
                                                   radius=.014,color=(1.,.2,.2,.95))
                net_fx=row["left_fx"]+row["right_fx"]
                if abs(net_fx/mass)>.1:
                    env.scene.draw_debug_arrow(pos=com,vec=np.array([net_fx*.015,0,0]),
                                               radius=.018,color=(1.,.9,.1,.95))
                cam.set_pose(pos=np.array([base[0],base[1]-2.5,.75]),
                             lookat=np.array([base[0],base[1],.75]),up=(0.,0.,1.))
                rgb=cam.render()
                if isinstance(rgb,tuple): rgb=rgb[0]
                if rgb is None: raise RuntimeError(f"No camera frame at {ts:.2f}s")
                if hasattr(rgb,"cpu"): rgb=rgb.cpu().numpy()
                rgb=np.asarray(rgb)
                if rgb.ndim!=3 or rgb.shape[-1] not in (3,4):
                    raise RuntimeError(f"Unexpected RGB shape: {rgb.shape}")
                if np.issubdtype(rgb.dtype,np.floating) and np.nanmax(rgb)<=1.0: rgb=rgb*255
                frames.append(np.clip(rgb[...,:3],0,255).astype(np.uint8).copy())
            print(f"t={ts:.2f}s  vx={row['com_vx']:.2f} m/s",flush=True)
    full={key:np.asarray([row[key] for row in history],dtype=float) for key in history[0]}
    derive_signals(full)
    keep=(full["time_s"]>=first*dt-1e-8)&(full["time_s"]<=last*dt+1e-8)
    data={k:v[keep] for k,v in full.items()}
    panels=plot_config(args.side,data)
    ref=refs[args.side+"_hip"][1]+" / "+refs[args.side+"_foot"][1]
    with (save_dir/"timeseries.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(data.keys());writer.writerows(zip(*data.values()))
    metadata=dict(model=str(model),env_module=args.env_module,train_module=args.train_module,
        dt=dt,start_s=float(data["time_s"][0]),end_s=float(data["time_s"][-1]),
        side=args.side,slow_ratio=args.slow_ratio,threshold=args.contact_threshold,
        reference_links=refs,torque_source=joint_reader.torque_source if joint_reader else "skipped",
        com_note="Mass-weighted link origins / reported link velocities; not verified exact whole-body CoM.",
        geometry_note="Sagittal world x-z plane. Foot and hip references are link origins; foot origin is not CoP. Base position used as pelvis proxy if hip link ambiguous. Velocities from finite differences.",
        time_note="First post-step sample labelled 0.00 s, same as legacy evaluator.",
        max_abs_vx_residual=float(np.max(np.abs(data[args.side+"_vx_residual"]))))
    (save_dir/"metadata.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf-8")
    phase_summary(data,args.side,dt,args.contact_threshold,save_dir)
    fig,*_=figure(data,panels,dt,args.contact_threshold,args.side,ref)
    fig.savefig(save_dir/"detail.png",dpi=180,bbox_inches="tight")
    plt.close(fig)
    if not args.no_video:
        write_movie(save_dir/f"sync_slow_{args.slow_ratio:g}x.mp4",data,frames,panels,dt,
                    args.contact_threshold,args.side,ref,args.slow_ratio)
    print(f"Saved to: {save_dir.resolve()}")
    print(f"Velocity decomposition residual: {metadata['max_abs_vx_residual']:.3e} m/s")


if __name__=="__main__":
    main()
