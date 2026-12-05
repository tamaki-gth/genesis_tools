import os
import sys
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


# デフォルトの読み込み元ディレクトリ（~/logs/sbr1_locomotion）
DEFAULT_BASE_DIR = os.path.expanduser("~/logs/sbr1_locomotion")
# デフォルトの保存先ディレクトリ（~/logs/sbr1_locomotion）
DEFAULT_OUT_DIR = os.path.expanduser("~/logs/sbr1_locomotion")


def resolve_log_dir(target):
    """実験名（例: auto_sat_trial_1）またはパスからログディレクトリを特定する"""
    expanded = os.path.expanduser(target)
    if os.path.isdir(expanded):
        return expanded

    candidate = os.path.join(DEFAULT_BASE_DIR, target)
    if os.path.isdir(candidate):
        return candidate

    raise FileNotFoundError(
        f"指定された学習ログが見つかりません: '{target}'\n"
        f"確認した場所: '{expanded}' および '{candidate}'"
    )


def load_scalars(log_dir):
    """TensorBoardログから全スカラーデータを読み込む"""
    ea = EventAccumulator(log_dir, size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])

    data = {}
    for tag in tags:
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        data[tag] = (steps, values)
    return data


def plot_rewards(log_dir, out_dir=None, episode_length_s=None):
    data = load_scalars(log_dir)
    if not data:
        print("ログ内にスカラーデータが見つかりませんでした。")
        return

    exp_name = os.path.basename(os.path.normpath(log_dir))

    # タグの自動分類
    total_reward_tag = next((t for t in data if "mean_reward" in t), None)
    breakdown_tags = sorted([t for t in data if "rew_" in t])

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # --- 上段: 総報酬のみ ---
    ax1 = axes[0]
    if total_reward_tag:
        steps, vals = data[total_reward_tag]
        ax1.plot(steps, vals, label="Mean Total Reward", color="#1f77b4", linewidth=2.0)
    ax1.set_ylabel("Total Reward", fontsize=11, fontweight="bold")
    ax1.set_title(f"Total Reward & Breakdown: {exp_name}", fontsize=13, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left")

    # --- 下段: 報酬の内訳（Episode/rew_...） ---
    ax2 = axes[1]
    scale = episode_length_s if episode_length_s is not None else 1.0
    for tag in breakdown_tags:
        steps, vals = data[tag]
        scaled_vals = [v * scale for v in vals]
        short_name = tag.split("/")[-1].replace("rew_", "")
        ax2.plot(steps, scaled_vals, label=short_name, linewidth=1.6)

    ax2.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    ax2.set_xlabel("Iteration", fontsize=11, fontweight="bold")
    y_label = f"Reward Breakdown (x{scale:.0f}s)" if episode_length_s else "Reward Breakdown (per sec)"
    ax2.set_ylabel(y_label, fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    if breakdown_tags:
        ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)

    plt.tight_layout()

    # 保存先（未指定なら常に ~/logs に保存）
    if out_dir is None:
        out_dir = DEFAULT_OUT_DIR
    else:
        out_dir = os.path.expanduser(out_dir)

    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"{exp_name}_reward.png")

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"グラフを保存しました: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="指定した学習の総報酬と報酬内訳をグラフ保存する")
    parser.add_argument("target", type=str, help="学習名（例: auto_sat_trial_1）またはログフォルダのパス")
    parser.add_argument("--out_dir", type=str, default=None, help="画像の保存先ディレクトリ（未指定なら ~/logs）")
    parser.add_argument("--scale", type=float, default=None, help="内訳に掛ける倍率（例: 20 を指定すると20秒合計換算で表示）")
    args = parser.parse_args()

    try:
        log_dir = resolve_log_dir(args.target)
        print(f"読み込み中: {log_dir}")
        plot_rewards(log_dir, out_dir=args.out_dir, episode_length_s=args.scale)
    except Exception as e:
        print(f"エラー: {e}", file=sys.stderr)
        sys.exit(1)