"""
A2C (Advantage Actor-Critic) for LunarLander-v3 -- PyTorch + Gymnasium (single file)

Policy (actor) and value function (critic) are trained jointly with GAE advantages,
periodic greedy evaluation, best-checkpoint selection and an optional rollback to the
best checkpoint after a collapse. Five independent seeds are trained and evaluated.

Install (Box2D is required; a conda env with Python 3.10/3.11 is the easiest):
    pip install -r requirements.txt

Run:
    python a2c_lunarlander.py

Outputs (written to OUT_DIR): models (*.pt), logs (*.csv), training_curves.png,
eval_metrics.csv, eval_returns.png, landing GIFs, landing_sequence PNGs, demo_notes.txt
"""
# ------------------------- user switches -------------------------
RUN_TRAIN = True        # train all seeds and save models/logs/curves
RUN_EVAL = True         # evaluate saved models, build table, GIFs
SHOW_PLOTS = False      # True: open plot windows (blocks until closed)
SAVE_TO_DRIVE = False   # True only inside Google Colab
# -----------------------------------------------------------------
try:
    from IPython import get_ipython
    IN_NOTEBOOK = get_ipython() is not None and hasattr(get_ipython(), "kernel")
except ImportError:
    IN_NOTEBOOK = False

import copy, csv, os, random, warnings
from collections import deque
from types import SimpleNamespace

import gymnasium as gym
import matplotlib
if not (IN_NOTEBOOK or SHOW_PLOTS):
    matplotlib.use("Agg")             # save figures to files, no windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
try:
    from IPython.display import Image as IPImage, display
except ImportError:
    IPImage, display = None, print
from PIL import Image
from torch.distributions import Categorical

def show_fig():
    if IN_NOTEBOOK or SHOW_PLOTS:
        plt.show()
    else:
        plt.close("all")


def show_table(df):
    if IN_NOTEBOOK:
        display(df)
    else:
        print(df.to_string())


ENV_ID = "LunarLander-v3"
SOLVED_SCORE = 200.0

OUT_DIR = "results_v4"                 # folder next to this script
if SAVE_TO_DRIVE:                      # only for Google Colab
    from google.colab import drive
    drive.mount("/content/drive")
    OUT_DIR = "/content/drive/MyDrive/A2C_LunarLander/results_v4"
os.makedirs(OUT_DIR, exist_ok=True)
print("Output directory:", os.path.abspath(OUT_DIR))

cfg = SimpleNamespace(
    seeds=[1, 2, 3, 4, 5],
    out_dir=OUT_DIR,
    # ---- training ----
    total_steps=1_500_000,     # upper bound per seed
    n_envs=8,                  # parallel environments
    n_steps=16,                # rollout length -> batch = 128
    hidden=128,
    lr=3e-4,
    lr_final_frac=0.0,         # lr decays linearly to lr * lr_final_frac
    gamma=0.995,
    gae_lambda=0.95,
    vf_coef=0.5,
    ent_coef=0.005,
    reward_scale=0.01,         # rewards (+-100) scaled for learning only
    max_grad_norm=0.5,
    norm_adv=True,
    log_every=100,
    smooth=20,
    # ---- periodic evaluation / checkpoint selection ----
    eval_every_steps=20_000,
    eval_episodes_during=20,   # greedy episodes per periodic evaluation
    eval_seed_base=20_000,     # validation seeds (separate from test seeds)
    stop_score=230.0,          # stop when periodic-eval mean return >= this
    rollback=True,             # on collapse: reload best weights, halve lr
    rollback_drop=150.0,
    rollback_min_best=100.0,   # rollback only after the agent has really learned something
    rollback_lr_factor=0.5,
    # ---- final test ----
    final_eval_episodes=100,
    test_seed_base=10_000,     # test seeds (never used for selection)
    demo_seed_base=30_000,     # seeds searched for the demo episode
    demo_tries=60,
)
print("torch", torch.__version__)


def mlp(in_dim, out_dim, hidden, out_gain):
    net = nn.Sequential(
        nn.Linear(in_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            nn.init.zeros_(m.bias)
    nn.init.orthogonal_(net[-1].weight, gain=out_gain)
    return net


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.actor = mlp(obs_dim, n_actions, hidden, out_gain=0.01)
        self.critic = mlp(obs_dim, 1, hidden, out_gain=1.0)

    def forward(self, x):
        return self.actor(x), self.critic(x).squeeze(-1)


def make_model(c):
    env = gym.make(ENV_ID)
    model = ActorCritic(env.observation_space.shape[0], env.action_space.n, c.hidden)
    env.close()
    return model


def classify(last_reward, terminated):
    # +100 for landing at rest, -100 for crash / leaving the screen
    if terminated and last_reward >= 90:
        return "landed"
    if terminated and last_reward <= -90:
        return "crashed"
    return "timeout"


def pick_action(model, obs):
    with torch.no_grad():
        logits, _ = model(torch.as_tensor(obs, dtype=torch.float32))
    return logits.argmax().item()          # greedy policy


def play(model, seed, render=False, frame_skip=3, max_frames=700):
    env = gym.make(ENV_ID, render_mode="rgb_array" if render else None)
    obs, _ = env.reset(seed=seed)
    done, total, steps, last_r, term, frames = False, 0.0, 0, 0.0, False, []
    while not done:
        obs, r, term, trunc, _ = env.step(pick_action(model, obs))
        total += r; steps += 1; last_r = r
        done = term or trunc
        if render and steps % frame_skip == 0 and len(frames) < max_frames:
            frames.append(env.render())
    if render:
        frames.append(env.render())
    env.close()
    return total, steps, classify(last_r, term), frames


def run_episodes(model, n_episodes, seed_base):
    eps = []
    for k in range(n_episodes):
        total, steps, outcome, _ = play(model, seed_base + k)
        eps.append({"return": total, "length": steps, "outcome": outcome})
    return eps


LOG_KEYS = ["step", "avg_return", "avg_len", "success", "pi_loss", "v_loss",
            "entropy", "expl_var", "lr"]
EVAL_KEYS = ["step", "ret", "success", "landed"]


def train(c, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    envs = [gym.make(ENV_ID) for _ in range(c.n_envs)]
    obs = np.stack([e.reset(seed=seed * 100 + i)[0] for i, e in enumerate(envs)])
    model = make_model(c)                       # CPU: small MLP, fastest here
    optimizer = torch.optim.Adam(model.parameters(), lr=c.lr, eps=1e-5)

    n_updates = c.total_steps // (c.n_envs * c.n_steps)
    ep_ret = np.zeros(c.n_envs)
    ep_len = np.zeros(c.n_envs, dtype=int)
    recent_ret, recent_len = deque(maxlen=100), deque(maxlen=100)
    logs = {k: [] for k in LOG_KEYS}
    evals = {k: [] for k in EVAL_KEYS}
    rollbacks = []
    best_eval, best_state, best_opt = -np.inf, None, None
    lr_scale, next_eval, global_step = 1.0, c.eval_every_steps, 0
    best_path = os.path.join(c.out_dir, f"model_seed{seed}_best.pt")

    for update in range(1, n_updates + 1):
        decay = 1.0 - (1.0 - c.lr_final_frac) * (update - 1) / n_updates
        lr_now = c.lr * lr_scale * decay
        for g in optimizer.param_groups:
            g["lr"] = lr_now

        obs_buf, act_buf, rew_buf, done_buf, val_buf = [], [], [], [], []

        for _ in range(c.n_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                logits, value = model(obs_t)
                action = Categorical(logits=logits).sample()
            act_np = action.numpy()

            next_obs = np.empty_like(obs)
            rewards = np.zeros(c.n_envs, dtype=np.float32)
            dones = np.zeros(c.n_envs, dtype=np.float32)
            for i, env in enumerate(envs):
                o, r, terminated, truncated, _ = env.step(int(act_np[i]))
                ep_ret[i] += r                    # unscaled, for logging
                ep_len[i] += 1
                r = r * c.reward_scale            # scaled, for learning
                if truncated and not terminated:  # time limit -> bootstrap
                    with torch.no_grad():
                        _, v_final = model(torch.as_tensor(o, dtype=torch.float32))
                    r = r + c.gamma * v_final.item()
                done = terminated or truncated
                if done:
                    recent_ret.append(ep_ret[i]); recent_len.append(ep_len[i])
                    ep_ret[i], ep_len[i] = 0.0, 0
                    o, _ = env.reset()
                next_obs[i], rewards[i], dones[i] = o, r, float(done)

            obs_buf.append(obs_t); act_buf.append(action); val_buf.append(value)
            rew_buf.append(torch.as_tensor(rewards))
            done_buf.append(torch.as_tensor(dones))
            obs = next_obs
            global_step += c.n_envs

        # GAE
        with torch.no_grad():
            _, next_value = model(torch.as_tensor(obs, dtype=torch.float32))
        adv = torch.zeros(c.n_steps, c.n_envs)
        last = torch.zeros(c.n_envs)
        for t in reversed(range(c.n_steps)):
            nv = next_value if t == c.n_steps - 1 else val_buf[t + 1]
            nonterm = 1.0 - done_buf[t]
            delta = rew_buf[t] + c.gamma * nv * nonterm - val_buf[t]
            last = delta + c.gamma * c.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + torch.stack(val_buf)

        # joint loss
        b_obs, b_act = torch.cat(obs_buf), torch.cat(act_buf)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        if c.norm_adv:
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        logits, values = model(b_obs)
        dist = Categorical(logits=logits)
        entropy = dist.entropy().mean()
        policy_loss = -(dist.log_prob(b_act) * b_adv).mean()
        value_loss = 0.5 * (b_ret - values).pow(2).mean()
        loss = policy_loss + c.vf_coef * value_loss - c.ent_coef * entropy

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), c.max_grad_norm)
        optimizer.step()

        # logging
        expl_var = (1.0 - (b_ret - values.detach()).var() / (b_ret.var() + 1e-8)).item()
        have = len(recent_ret) > 0
        row = {
            "step": global_step,
            "avg_return": float(np.mean(recent_ret)) if have else np.nan,
            "avg_len": float(np.mean(recent_len)) if have else np.nan,
            "success": float(np.mean(np.array(recent_ret) >= SOLVED_SCORE)) if have else np.nan,
            "pi_loss": policy_loss.item(), "v_loss": value_loss.item(),
            "entropy": entropy.item(), "expl_var": expl_var, "lr": lr_now,
        }
        for k in LOG_KEYS:
            logs[k].append(row[k])

        if update % c.log_every == 0 and have:
            print(f"[seed {seed}] update {update:5d}/{n_updates} | steps {global_step:8d} | "
                  f"train_return {row['avg_return']:8.2f} | len {row['avg_len']:6.1f} | "
                  f"H {row['entropy']:5.3f} | EV {expl_var:5.2f} | lr {lr_now:.2e}")

        # ---------------- periodic greedy evaluation ----------------
        stop = False
        if global_step >= next_eval:
            next_eval += c.eval_every_steps
            eps = run_episodes(model, c.eval_episodes_during, c.eval_seed_base)
            rets = np.array([e["return"] for e in eps])
            m = float(rets.mean())
            evals["step"].append(global_step)
            evals["ret"].append(m)
            evals["success"].append(float(np.mean(rets >= SOLVED_SCORE) * 100))
            evals["landed"].append(float(np.mean([e["outcome"] == "landed" for e in eps]) * 100))
            tag = ""
            if m > best_eval:
                best_eval = m
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                torch.save(best_state, best_path)
                best_opt = copy.deepcopy(optimizer.state_dict())
                tag = "  <- new best"
            elif (c.rollback and best_state is not None and best_eval >= c.rollback_min_best
                  and m < best_eval - c.rollback_drop):
                model.load_state_dict(best_state)
                optimizer.load_state_dict(copy.deepcopy(best_opt))   # restore Adam moments too
                lr_scale = max(lr_scale * c.rollback_lr_factor, 0.25)
                rollbacks.append(global_step)
                tag = f"  <- COLLAPSE: rolled back to best, lr scale = {lr_scale:.2f}"
            print(f"[seed {seed}] EVAL @ {global_step}: return {m:7.1f} | "
                  f"landed {evals['landed'][-1]:5.1f}% | best {best_eval:7.1f}{tag}")
            if m >= c.stop_score:
                print(f"[seed {seed}] reached stop_score ({c.stop_score}) -> stopping early")
                stop = True
        if stop:
            break

    torch.save(model.state_dict(), os.path.join(c.out_dir, f"model_seed{seed}.pt"))
    if best_state is None:                       # no eval ran (very short run)
        torch.save(model.state_dict(), best_path)
    for name, d, keys in (("logs", logs, LOG_KEYS), ("evals", evals, EVAL_KEYS)):
        with open(os.path.join(c.out_dir, f"{name}_seed{seed}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(keys)
            for r in zip(*[d[k] for k in keys]):
                w.writerow(r)
    evals["rollbacks"] = rollbacks
    for e in envs:
        e.close()
    return logs, evals


def smooth(y, w):
    y = np.asarray(y, dtype=float)
    if w <= 1:
        return y
    out = np.full_like(y, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(len(y)):
            seg = y[max(0, i - w + 1): i + 1]
            if not np.all(np.isnan(seg)):
                out[i] = np.nanmean(seg)
    return out


def draw_panel(ax, data, ykey, title, window=1, hline=None, rollbacks=None):
    multi = len(data) > 1
    curves = []
    for seed, d in data.items():
        if len(d["step"]) == 0:
            continue
        x, y = np.asarray(d["step"]), smooth(d[ykey], window)
        ax.plot(x, y, lw=1.0, alpha=0.5 if multi else 1.0, label=f"seed {seed}")
        curves.append((x, y))
    if multi and curves:
        L = min(len(cv[0]) for cv in curves)
        xs = curves[0][0][:L]
        ys = np.vstack([cv[1][:L] for cv in curves])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m, s = np.nanmean(ys, axis=0), np.nanstd(ys, axis=0)
        ax.plot(xs, m, color="k", lw=2.0, label="mean")
        ax.fill_between(xs, m - s, m + s, color="k", alpha=0.12)
    if hline is not None:
        ax.axhline(hline, color="r", ls="--", lw=1, label=f"{hline:.0f}")
    if rollbacks:
        for k, rb in enumerate(rollbacks):
            ax.axvline(rb, color="m", ls=":", lw=1, label="rollback" if k == 0 else None)
    ax.set_title(title); ax.set_xlabel("environment steps")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)


def plot_training(all_logs, all_evals, path, window):
    fig, axes = plt.subplots(2, 4, figsize=(21, 9))
    a = axes.ravel()
    all_rb = sorted(sum([ev.get("rollbacks", []) for ev in all_evals.values()], []))
    draw_panel(a[0], all_logs, "avg_return", "Training return (mean of last 100 episodes)", hline=SOLVED_SCORE)
    draw_panel(a[1], all_evals, "ret", "Evaluation return (greedy, held-out seeds)", hline=SOLVED_SCORE, rollbacks=all_rb)
    draw_panel(a[2], all_evals, "landed", "Evaluation: successful landings (%)")
    draw_panel(a[3], all_logs, "avg_len", "Training episode length")
    draw_panel(a[4], all_logs, "pi_loss", "Policy loss", window)
    draw_panel(a[5], all_logs, "v_loss", "Value loss", window)
    draw_panel(a[6], all_logs, "entropy", "Policy entropy", window)
    draw_panel(a[7], all_logs, "expl_var", "Explained variance of critic", window)
    fig.suptitle("A2C on LunarLander-v3 - training curves", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    show_fig()
    print("Saved", path)


def summarize(eps):
    r = np.array([e["return"] for e in eps])
    n = len(eps)
    cnt = lambda o: sum(e["outcome"] == o for e in eps) / n * 100
    return {
        "episodes": n,
        "mean_return": r.mean(), "std_return": r.std(), "median_return": np.median(r),
        "min_return": r.min(), "max_return": r.max(),
        "success_rate_%": float(np.mean(r >= SOLVED_SCORE) * 100),
        "landed_%": cnt("landed"), "crashed_%": cnt("crashed"), "timeout_%": cnt("timeout"),
        "mean_length": float(np.mean([e["length"] for e in eps])),
    }


def load_model(c, seed, variant):
    name = f"model_seed{seed}_best.pt" if variant == "best" else f"model_seed{seed}.pt"
    path = os.path.join(c.out_dir, name)
    if not os.path.exists(path):
        return None
    model = make_model(c)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def evaluate_all(c, seeds):
    rows, store = {}, {}
    for variant in ("best", "final"):
        pool = []
        for seed in seeds:
            model = load_model(c, seed, variant)
            if model is None:
                continue
            eps = run_episodes(model, c.final_eval_episodes, c.test_seed_base)
            store[(variant, seed)] = eps
            pool += eps
            rows[f"{variant} model, seed {seed}"] = summarize(eps)
        if len(seeds) > 1 and pool:
            rows[f"{variant} model, ALL seeds"] = summarize(pool)
    df = pd.DataFrame(rows).T
    df.to_csv(os.path.join(c.out_dir, "eval_metrics.csv"))
    show_table(df.round(2))

    # bar plots of per-episode returns: row 1 = best, row 2 = final
    n = len(seeds)
    fig, axes = plt.subplots(2, n, figsize=(6 * n, 8), squeeze=False)
    colors = {"landed": "tab:green", "crashed": "tab:red", "timeout": "tab:orange"}
    for r_i, variant in enumerate(("best", "final")):
        for c_i, seed in enumerate(seeds):
            ax = axes[r_i][c_i]
            eps = store.get((variant, seed))
            if not eps:
                ax.axis("off"); continue
            rets = [e["return"] for e in eps]
            ax.bar(range(len(rets)), rets, color=[colors[e["outcome"]] for e in eps])
            ax.axhline(SOLVED_SCORE, color="k", ls="--", lw=1)
            ax.axhline(np.mean(rets), color="b", lw=1.2, label=f"mean = {np.mean(rets):.1f}")
            ax.set_title(f"{variant} model, seed {seed} (green=landed, red=crashed, orange=timeout)", fontsize=8)
            ax.set_xlabel("test episode"); ax.set_ylabel("return")
            ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(c.out_dir, "eval_returns.png")
    fig.savefig(p, dpi=150); show_fig(); print("Saved", p)
    return df


def find_landing_seed(model, n_tries, seed_base):
    best = None
    for k in range(n_tries):
        s = seed_base + k
        total, steps, outcome, _ = play(model, s)
        if outcome == "landed" and total >= SOLVED_SCORE:
            return s, total, k + 1, True
        if best is None or total > best[1]:
            best = (s, total)
    return best[0], best[1], n_tries, False


def make_demo(c, seed, variant="best"):
    model = load_model(c, seed, variant)
    if model is None:
        return
    s, total, tries, ok = find_landing_seed(model, c.demo_tries, c.demo_seed_base)
    total, steps, outcome, frames = play(model, s, render=True)
    note = (f"seed {seed} ({variant} model): demo episode env-seed {s}, return {total:.1f}, "
            f"outcome={outcome}, found after {tries} tried episodes "
            f"({'successful landing' if ok else 'NO successful landing found'})")
    print(note)
    with open(os.path.join(c.out_dir, "demo_notes.txt"), "a") as f:
        f.write(note + "\n")
    gif = os.path.join(c.out_dir, f"landing_seed{seed}_{variant}.gif")
    imgs = [Image.fromarray(fr) for fr in frames]
    imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=60, loop=0)
    if IN_NOTEBOOK:
        display(IPImage(filename=gif))
    # filmstrip of key frames (for the report)
    idx = np.linspace(0, len(frames) - 1, 8).astype(int)
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.5))
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(frames[i]); ax.axis("off"); ax.set_title(f"step ~ {i * 3}", fontsize=9)
    fig.suptitle(f"Landing sequence (seed {seed}, {variant} model, return {total:.1f})")
    fig.tight_layout()
    p = os.path.join(c.out_dir, f"landing_sequence_seed{seed}_{variant}.png")
    fig.savefig(p, dpi=150); show_fig(); print("Saved", p)


def main():
    os.makedirs(cfg.out_dir, exist_ok=True)
    if RUN_TRAIN:
        all_logs, all_evals = {}, {}
        for s in cfg.seeds:
            all_logs[s], all_evals[s] = train(cfg, s)
        plot_training(all_logs, all_evals,
                      os.path.join(cfg.out_dir, "training_curves.png"), cfg.smooth)
    if RUN_EVAL:
        evaluate_all(cfg, cfg.seeds)
        for s in cfg.seeds:
            make_demo(cfg, s, "best")


if __name__ == "__main__":
    main()
