import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

def setup_english_font():
    candidate_fonts = [
        "Times New Roman",
        "Arial",
        "DejaVu Sans"
    ]

    available_fonts = {f.name for f in font_manager.fontManager.ttflist}

    selected_font = None
    for font_name in candidate_fonts:
        if font_name in available_fonts:
            selected_font = font_name
            break

    if selected_font is None:
        print("[WARN] No preferred English font detected. Fallback to DejaVu Sans.")
        selected_font = "DejaVu Sans"

    plt.rcParams["font.family"] = selected_font
    plt.rcParams["axes.unicode_minus"] = False

    print(f"[INFO] Current plotting font: {selected_font}")

ROOT_DIR = Path(__file__).resolve().parents[1]

UPDATE_CSV = ROOT_DIR / "data" / "raw" / "ppo_update_log_case3_2500.csv"
TRAIN_CSV = ROOT_DIR / "data" / "raw" / "ppo_train_log_case3_2500.csv"
OUT_DIR = ROOT_DIR / "figures"

FALLBACK_UPDATE_CSV = Path("../data/raw/ppo_update_log_case3_2500.csv")
FALLBACK_TRAIN_CSV = Path("../data/raw/ppo_train_log_case3_2500.csv")
FALLBACK_OUT_DIR = Path("../data/fig")

TRAIN_SMOOTH_WINDOW = 80
UPDATE_SMOOTH_WINDOW = 40
DPI = 220

SHOW_RAW_CURVE = True
RAW_ALPHA = 0.25
SMOOTH_LINEWIDTH = 2.0
RAW_LINEWIDTH = 1.0

SHOW_BEST_CURVE = True
BEST_LINEWIDTH = 2.0
BEST_ALPHA = 0.95

FIG_A_SIZE = (12, 8)
FIG_B_SIZE = (8, 8)

def resolve_input_path(primary: str, fallback: Path) -> Path:
    p = Path(primary)
    if p.exists():
        return p
    if fallback.exists():
        print(f"[INFO] Primary path not found. Using fallback file: {fallback}")
        return fallback
    raise FileNotFoundError(
        f"Input file not found: {primary}, and fallback file also not found: {fallback}"
    )


def resolve_output_dir(primary: Path, fallback: Path) -> Path:
    try:
        primary.mkdir(parents=True, exist_ok=True)
        return primary
    except Exception as e:
        print(f"[WARN] Failed to create output directory {primary}, reason: {e}")
        fallback.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Using fallback output directory: {fallback}")
        return fallback


def rolling_mean(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=1).mean()


def ensure_columns(df: pd.DataFrame, required_cols, csv_name: str):
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_name} is missing required columns: {missing}\nCurrent columns: {list(df.columns)}")


def sanitize_series(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def maybe_plot_raw_and_smooth(ax,
                              x,
                              y,
                              title,
                              xlabel,
                              ylabel,
                              smooth_window,
                              raw_label=None,
                              smooth_label=None,
                              abs_value=False,
                              ylim=None):
    y_plot = y.abs() if abs_value else y
    y_smooth = rolling_mean(y_plot, smooth_window)

    if SHOW_RAW_CURVE:
        ax.plot(
            x, y_plot,
            linewidth=RAW_LINEWIDTH,
            alpha=RAW_ALPHA,
            label=raw_label if raw_label else "Raw Curve"
        )

    ax.plot(
        x, y_smooth,
        linewidth=SMOOTH_LINEWIDTH,
        label=smooth_label if smooth_label else f"Moving Average (window={smooth_window})"
    )

    ax.set_title(title, fontsize=13)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, alpha=0.3)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(loc="best", fontsize=10)


def plot_metric_with_best(ax,
                          x,
                          cur_series,
                          best_series,
                          title,
                          xlabel,
                          ylabel,
                          smooth_window,
                          cur_raw_label,
                          cur_smooth_label,
                          best_label):
    cur_smooth = rolling_mean(cur_series, smooth_window)

    if SHOW_RAW_CURVE:
        ax.plot(
            x, cur_series,
            linewidth=RAW_LINEWIDTH,
            alpha=RAW_ALPHA,
            label=cur_raw_label
        )

    ax.plot(
        x, cur_smooth,
        linewidth=SMOOTH_LINEWIDTH,
        label=cur_smooth_label
    )

    if SHOW_BEST_CURVE and best_series is not None:
        ax.plot(
            x, best_series,
            linewidth=BEST_LINEWIDTH,
            alpha=BEST_ALPHA,
            label=best_label
        )

    ax.set_title(title, fontsize=13)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=10)

def add_panel_label(ax, label: str):
    ax.text(
        0.02, 0.96, label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
        ha="left"
    )


# =========================
# Fig. A
# Training losses and value estimation
# (a) Policy loss
# (b) Entropy
# (c) Value loss
# (d) Explained variance
# =========================
def plot_fig_a_training_losses_and_value_estimation(update_df: pd.DataFrame, out_path: Path):
    ensure_columns(
        update_df,
        ["update_id", "policy_loss", "value_loss", "entropy_loss", "explained_variance"],
        "ppo_update csv"
    )

    x = sanitize_series(update_df, "update_id")
    policy_loss = sanitize_series(update_df, "policy_loss")
    value_loss = sanitize_series(update_df, "value_loss")
    entropy_loss = sanitize_series(update_df, "entropy_loss")
    explained_variance = sanitize_series(update_df, "explained_variance")

    fig, axes = plt.subplots(2, 2, figsize=FIG_A_SIZE)
    axes = axes.flatten()

    # (a) Policy loss
    maybe_plot_raw_and_smooth(
        axes[0], x, policy_loss,
        title="Policy Loss",
        xlabel="Update Steps",
        ylabel="|Policy Loss|",
        smooth_window=UPDATE_SMOOTH_WINDOW,
        raw_label="Raw |Policy Loss|",
        smooth_label="Smoothed |Policy Loss|",
        abs_value=True
    )
    add_panel_label(axes[0], "(a)")

    # (b) Entropy
    maybe_plot_raw_and_smooth(
        axes[1], x, entropy_loss,
        title="Entropy",
        xlabel="Update Steps",
        ylabel="Entropy",
        smooth_window=UPDATE_SMOOTH_WINDOW,
        raw_label="Raw Entropy",
        smooth_label="Smoothed Entropy"
    )
    add_panel_label(axes[1], "(b)")

    # (c) Value loss
    maybe_plot_raw_and_smooth(
        axes[2], x, value_loss,
        title="Value Loss",
        xlabel="Update Steps",
        ylabel="Value Loss",
        smooth_window=UPDATE_SMOOTH_WINDOW,
        raw_label="Raw Value Loss",
        smooth_label="Smoothed Value Loss"
    )
    add_panel_label(axes[2], "(c)")

    # (d) Explained variance
    ev_min = explained_variance.min(skipna=True)
    ev_ylim_low = min(-0.1, ev_min - 0.05) if pd.notna(ev_min) else -0.1

    maybe_plot_raw_and_smooth(
        axes[3], x, explained_variance,
        title="Explained Variance",
        xlabel="Update Steps",
        ylabel="Explained Variance",
        smooth_window=UPDATE_SMOOTH_WINDOW,
        raw_label="Raw Explained Variance",
        smooth_label="Smoothed Explained Variance",
        ylim=(ev_ylim_low, 1.02)
    )
    add_panel_label(axes[3], "(d)")

    fig.suptitle("Training Losses and Value Estimation", fontsize=16, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Saved Fig. A: {out_path}")


# =========================
# Fig. B
# Training reward and macro-level objective
# (a) Episode reward
# (b) Macro-HPWL
# =========================
def plot_fig_b_training_reward_and_macro_objective(train_df: pd.DataFrame, out_path: Path):
    ensure_columns(
        train_df,
        ["episode", "ep_return"],
        "ppo3d_train csv"
    )

    x = sanitize_series(train_df, "episode")
    reward = sanitize_series(train_df, "ep_return")

    macro_hpwl_exists = "macro_HPWL" in train_df.columns
    best_macro_hpwl_exists = "best_macro_HPWL_so_far" in train_df.columns

    fig, axes = plt.subplots(2, 1, figsize=FIG_B_SIZE)

    # (a) Episode reward
    maybe_plot_raw_and_smooth(
        axes[0], x, reward,
        title="Episode Reward",
        xlabel="Episode",
        ylabel="Reward",
        smooth_window=TRAIN_SMOOTH_WINDOW,
        raw_label="Raw Reward",
        smooth_label="Smoothed Reward"
    )
    add_panel_label(axes[0], "(a)")

    # (b) Macro-HPWL
    if macro_hpwl_exists:
        macro_hpwl = sanitize_series(train_df, "macro_HPWL")
        best_macro_hpwl = sanitize_series(train_df, "best_macro_HPWL_so_far") if best_macro_hpwl_exists else None

        plot_metric_with_best(
            axes[1], x,
            cur_series=macro_hpwl,
            best_series=best_macro_hpwl,
            title="Macro-HPWL",
            xlabel="Episode",
            ylabel="Macro-HPWL",
            smooth_window=TRAIN_SMOOTH_WINDOW,
            cur_raw_label="Current Macro-HPWL",
            cur_smooth_label="Smoothed Macro-HPWL",
            best_label="Best-so-far Macro-HPWL"
        )
        if not best_macro_hpwl_exists:
            print("[WARN] Field not found in training log: best_macro_HPWL_so_far")
    else:
        axes[1].text(
            0.5, 0.5,
            "Field 'macro_HPWL' not found in CSV",
            ha="center", va="center", fontsize=12
        )
        axes[1].set_title("Macro-HPWL")
        axes[1].axis("off")
        print("[WARN] Field not found in training log: macro_HPWL")

    add_panel_label(axes[1], "(b)")

    fig.suptitle("Training Reward and Macro-Level Objective", fontsize=16, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Saved Fig. B: {out_path}")


# =========================
# 可选：输出训练摘要
# 改动说明：
# 1. 全部改成英文输出
# 2. 不影响图，仅用于日志检查
# =========================
def print_training_summary(train_df: pd.DataFrame, update_df: pd.DataFrame):
    print("\n========== Training Summary ==========")

    if "ep_return" in train_df.columns:
        reward = sanitize_series(train_df, "ep_return")
        print(f"[SUMMARY] ep_return: min={reward.min():.6f}, max={reward.max():.6f}, last={reward.iloc[-1]:.6f}")

    if "HPWL" in train_df.columns:
        hpwl = sanitize_series(train_df, "HPWL")
        print(f"[SUMMARY] HPWL: min={hpwl.min():.6f}, max={hpwl.max():.6f}, last={hpwl.iloc[-1]:.6f}")

    if "best_HPWL_so_far" in train_df.columns:
        best_hpwl = sanitize_series(train_df, "best_HPWL_so_far")
        print(f"[SUMMARY] best_HPWL_so_far: min={best_hpwl.min():.6f}, max={best_hpwl.max():.6f}, last={best_hpwl.iloc[-1]:.6f}")

    if "macro_HPWL" in train_df.columns:
        macro_hpwl = sanitize_series(train_df, "macro_HPWL")
        print(f"[SUMMARY] macro_HPWL: min={macro_hpwl.min():.6f}, max={macro_hpwl.max():.6f}, last={macro_hpwl.iloc[-1]:.6f}")

    if "best_macro_HPWL_so_far" in train_df.columns:
        best_macro_hpwl = sanitize_series(train_df, "best_macro_HPWL_so_far")
        print(f"[SUMMARY] best_macro_HPWL_so_far: min={best_macro_hpwl.min():.6f}, max={best_macro_hpwl.max():.6f}, last={best_macro_hpwl.iloc[-1]:.6f}")

    if "steps" in train_df.columns:
        steps = sanitize_series(train_df, "steps")
        print(f"[SUMMARY] steps: min={steps.min():.6f}, max={steps.max():.6f}, last={steps.iloc[-1]:.6f}")

    if "explained_variance" in update_df.columns:
        ev = sanitize_series(update_df, "explained_variance")
        print(f"[SUMMARY] explained_variance: min={ev.min():.6f}, max={ev.max():.6f}, last={ev.iloc[-1]:.6f}")

    if "value_loss" in update_df.columns:
        vl = sanitize_series(update_df, "value_loss")
        print(f"[SUMMARY] value_loss: min={vl.min():.6f}, max={vl.max():.6f}, last={vl.iloc[-1]:.6f}")

    print("======================================\n")


# =========================
# 主流程
# 改动说明：
# 1. 原来输出两张中文总图
# 2. 现在输出两张英文论文图：
#    - figA_training_losses_and_value_estimation.png
#    - figB_training_reward_and_macro_objective.png
# =========================
def main():
    setup_english_font()

    train_csv = resolve_input_path(TRAIN_CSV, FALLBACK_TRAIN_CSV)
    update_csv = resolve_input_path(UPDATE_CSV, FALLBACK_UPDATE_CSV)
    out_dir = resolve_output_dir(OUT_DIR, FALLBACK_OUT_DIR)

    train_df = pd.read_csv(train_csv)
    update_df = pd.read_csv(update_csv)

    print(f"[INFO] Loaded training log: {train_csv}")
    print(f"[INFO] Loaded update log: {update_csv}")
    print(f"[INFO] Training log columns: {list(train_df.columns)}")
    print(f"[INFO] Update log columns: {list(update_df.columns)}")

    fig_a_path = out_dir / "figA_training_losses_and_value_estimation.png"
    fig_b_path = out_dir / "figB_training_reward_and_macro_objective.png"

    plot_fig_a_training_losses_and_value_estimation(update_df, fig_a_path)
    plot_fig_b_training_reward_and_macro_objective(train_df, fig_b_path)
    print_training_summary(train_df, update_df)

    print("[FINISH] All figures have been generated.")
    print(f"Fig. A: {fig_a_path}")
    print(f"Fig. B: {fig_b_path}")


if __name__ == "__main__":
    main()