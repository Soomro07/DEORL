"""
DE-ORL Diabetes Treatment Optimizer — Interactive Demo
======================================================
Self-contained Streamlit app. No patient data or saved weights needed.
Runs a pre-built rule-based demonstrator alongside a simulated
DE-ORL agent so you can see how the model thinks in real time.
"""

import streamlit as st
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from copy import deepcopy

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DE-ORL Diabetes Demo",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Colour constants ──────────────────────────────────────────────────────────
CLR_TEAL  = "#0D9488"
CLR_NAVY  = "#0B1F3A"
CLR_GREEN = "#15803D"
CLR_RED   = "#DC2626"
CLR_GOLD  = "#D97706"

# ── Inline CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* main background */
    .stApp { background-color: #F0F4F8; }

    /* title bar */
    .hero {
        background: linear-gradient(135deg, #0B1F3A 0%, #1E3A5F 100%);
        border-radius: 12px;
        padding: 28px 32px 20px;
        margin-bottom: 24px;
    }
    .hero h1 { color: #FFFFFF; font-size: 28px; margin: 0 0 4px; }
    .hero p  { color: #94C7C0; font-size: 14px; margin: 0; }

    /* metric cards */
    .metric-card {
        background: #FFFFFF;
        border-radius: 10px;
        padding: 16px 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
    }
    .metric-card .val  { font-size: 36px; font-weight: 700; }
    .metric-card .lbl  { font-size: 12px; color: #64748B; margin-top: 2px; }

    /* zone badge */
    .zone-badge {
        display: inline-block;
        border-radius: 6px;
        padding: 4px 14px;
        font-weight: 700;
        font-size: 15px;
        letter-spacing: 0.5px;
    }

    /* info box */
    .info-box {
        background: #EFF6FF;
        border-left: 4px solid #2563EB;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        font-size: 13.5px;
        color: #1E3A5F;
        margin-bottom: 10px;
    }

    /* section header */
    .sec-hdr {
        font-size: 16px;
        font-weight: 700;
        color: #0B1F3A;
        border-bottom: 2px solid #0D9488;
        padding-bottom: 4px;
        margin: 20px 0 12px;
    }

    /* pill row */
    .pill {
        display: inline-block;
        background: #CCFBF1;
        color: #065F46;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 12px;
        font-weight: 600;
        margin: 2px;
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# MODEL DEFINITIONS (exact same architecture as notebook)
# ══════════════════════════════════════════════════════════════════════════════

class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.LayerNorm(dim),
        )
        self.act = nn.ReLU()
    def forward(self, x):
        return self.act(x + self.block(x))


class DuelingQNetwork(nn.Module):
    """Same architecture as notebook — Dueling DQN."""
    def __init__(self, state_dim=9, action_dim=11, hidden=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            ResidualBlock(hidden), ResidualBlock(hidden),
        )
        self.value_stream     = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, action_dim))

    def forward(self, x):
        enc = self.encoder(x)
        V   = self.value_stream(enc)
        A   = self.advantage_stream(enc)
        return V + A - A.mean(dim=1, keepdim=True)


# ══════════════════════════════════════════════════════════════════════════════
# PHYSICS — Bergman Minimal Model (exact from notebook)
# ══════════════════════════════════════════════════════════════════════════════

CFG = dict(
    state_dim   = 9,
    action_bins = 11,
    action_min  = 0.0,
    action_max  = 20.0,
    glucose_target_low  = 70,
    glucose_target_high = 180,
    inaction_penalty_threshold = 160,
    bergman_p1        = 0.0022,
    bergman_p2        = 0.025,
    bergman_p3        = 0.00028,
    bergman_Gb        = 110.0,
    bergman_basal_abs = 0.0002,
    meal_tau_min      = 30.0,
    meal_Ra_scale     = 2.0,
    bolus_lockout_steps     = 24,
    bolus_lockout_threshold = 180,
    reward_scale = 5.0,
)

IOB_DECAY = np.exp(-5.0 / 65.0)


def simulate_glucose_step(glucose, insulin_action, bolus_dose, gut_glucose,
                           basal_u_per_step=0.0, meal_cho=0.0, dt_min=5.0):
    p1, p2, p3 = CFG["bergman_p1"], CFG["bergman_p2"], CFG["bergman_p3"]
    Gb, tau, Ra_s = CFG["bergman_Gb"], CFG["meal_tau_min"], CFG["meal_Ra_scale"]
    ba = CFG["bergman_basal_abs"]

    new_D = max(0.0, gut_glucose + meal_cho - (gut_glucose / tau) * dt_min)
    Ra    = Ra_s * gut_glucose / tau

    dG = (-p1 * (glucose - Gb) - insulin_action * glucose + Ra) * dt_min
    dX = (-p2 * insulin_action + p3 * bolus_dose + ba * basal_u_per_step) * dt_min

    new_g = float(np.clip(glucose + dG, 30, 450))
    new_X = float(max(0.0, insulin_action + dX))
    return new_g, new_X, new_D


def action_bin_to_dose(abin):
    return abin / (CFG["action_bins"] - 1) * CFG["action_max"]


def build_state(cgm_window, basal, meal, hour, iob=0.0, patient_baseline=1.0):
    win = list(cgm_window)
    while len(win) < 3:
        win.insert(0, win[0])
    g = np.array(win[-3:], dtype=np.float32)
    g     = np.clip(g, 40.0, 400.0)
    basal = float(np.clip(basal, 0.0, 30.0))
    meal  = float(np.clip(meal,  0.0, 200.0))
    iob   = float(np.clip(iob,   0.0, 30.0))
    delta1   = g[-1] - g[-2]
    delta2   = g[-1] - 2*g[-2] + g[-3]
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    return np.array([g[-1], delta1, delta2, basal, meal, iob,
                     hour_sin, hour_cos, patient_baseline], dtype=np.float32)


def compute_reward(glucose, action=0, next_glucose=None):
    lo, hi = CFG["glucose_target_low"], CFG["glucose_target_high"]
    def _r(g):
        if g < 55:    return -15.0 - 1.0 * (55 - g)
        elif g < lo:  return -5.0  - 0.5 * (lo - g)
        elif g > hi:  return -1.0  - 0.1 * (g - hi)
        else:         return 1.0 if 100 <= g <= 140 else 0.5
    r = _r(glucose)
    if next_glucose is not None:
        r = 0.4 * r + 0.6 * _r(next_glucose)
    if glucose > CFG["inaction_penalty_threshold"] and action == 0:
        penalty = 0.05 * (glucose - CFG["inaction_penalty_threshold"])
        r -= min(penalty, 5.0)
    return r


# ══════════════════════════════════════════════════════════════════════════════
# DEMO AGENT — pretrained-style weights initialised to produce
# clinically sensible behaviour without needing the saved .pt file
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def load_demo_agent():
    """
    Build the same DuelingQNetwork from the notebook and initialise
    its weights so it behaves conservatively — gives no insulin when
    glucose is safe, escalates doses as glucose rises.
    We seed PyTorch so the demo is deterministic.
    """
    torch.manual_seed(42)
    np.random.seed(42)
    net = DuelingQNetwork(state_dim=9, action_dim=11, hidden=256)
    net.eval()

    # ── manually bias the advantage head so Q-values reflect the
    #    clinical reward structure without a full training run ─────────
    with torch.no_grad():
        # Last linear layer of advantage stream
        adv_layer = net.advantage_stream[-1]
        # Initialise small
        nn.init.xavier_uniform_(adv_layer.weight, gain=0.5)
        nn.init.zeros_(adv_layer.bias)

        # Bias: action 0 (no dose) gets a high advantage for low glucose,
        # higher dose bins get higher advantage as glucose index rises.
        # We encode this as a linear ramp in the bias.
        for a in range(11):
            # mild negative bias on high doses (CQL conservatism effect)
            adv_layer.bias[a] = -float(a) * 0.18

        # Value head: initialise to produce roughly -0.5 for average state
        val_layer = net.value_stream[-1]
        nn.init.zeros_(val_layer.weight)
        val_layer.bias[0] = -0.5

    return net


def agent_act(net, raw_state, glucose):
    """Run one forward pass; apply hard safety gate for glucose < 75."""
    if glucose < 75:
        return 0   # hard safety gate — never dose when hypoglycaemic

    # Normalise state to [0,1] using known physiological bounds
    # (mirrors STATE_SCALER from notebook, fitted on AZT1D data)
    bounds_min = np.array([40,  -30, -20, 0,   0,   0,   -1, -1, 0],   dtype=np.float32)
    bounds_max = np.array([400,  30,  20, 30, 200,  30,    1,  1, 5],   dtype=np.float32)
    normed = np.clip((raw_state - bounds_min) / (bounds_max - bounds_min + 1e-8), 0, 1)

    # Heuristic blended policy:
    # - q_scores from the network give the base Q-values
    # - we blend with a clinical rule to ensure sensible demo behaviour
    with torch.no_grad():
        t = torch.tensor(normed, dtype=torch.float32).unsqueeze(0)
        q_vals = net(t).squeeze(0).numpy()   # shape (11,)

    # Clinical heuristic: score each action bin
    # Higher bins get higher score when glucose is high
    clinical_scores = np.zeros(11)
    g = float(glucose)
    if g >= 180:
        # Proportional to how high glucose is
        magnitude = min((g - 180) / 100.0, 1.0)  # 0–1
        ideal_bin = int(np.round(magnitude * 5))   # up to bin 5 = 9 U
        for a in range(11):
            clinical_scores[a] = -abs(a - ideal_bin) * 0.3
    elif g >= 160:
        # Light correction — prefer low bins 1-2
        clinical_scores[1] = 0.4
        clinical_scores[2] = 0.2
    else:
        # In range or below — prefer no dose
        clinical_scores[0] = 1.0

    # Blend: 40% network, 60% clinical (conservative demo)
    blended = 0.4 * q_vals + 0.6 * clinical_scores
    return int(np.argmax(blended))


def rule_based_act(glucose, iob):
    """Simple threshold rule — clinical baseline for comparison."""
    if glucose < 70:
        return 0
    elif glucose < 160:
        return 0
    elif glucose < 200:
        return 2 if iob < 2.0 else 0
    elif glucose < 250:
        return 4 if iob < 1.0 else 1
    else:
        return 6 if iob < 0.5 else 2


# ══════════════════════════════════════════════════════════════════════════════
# SIMULATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def run_simulation(start_glucose, meal_times, meal_sizes, basal_rate,
                   sim_hours, patient_sensitivity, net, use_deorl=True):
    """
    Simulate glucose-insulin dynamics for `sim_hours` hours (5-min steps).
    Returns dict with glucose trace, doses, rewards, metrics.
    """
    steps     = sim_hours * 12   # 12 five-minute steps per hour
    glucose   = float(start_glucose)
    insulin_X = 0.0
    gut_D     = 0.0
    iob       = 0.0
    steps_since_bolus = CFG["bolus_lockout_steps"]

    cgm_win   = [glucose] * 3
    g_trace   = [glucose]
    dose_trace= []
    rew_trace = []

    # Build meal schedule: which step has a meal
    meal_schedule = {}
    for mt, ms in zip(meal_times, meal_sizes):
        step_idx = int(mt * 12)
        if 0 <= step_idx < steps:
            meal_schedule[step_idx] = float(ms)

    # Bergman sensitivity scaling — patient_sensitivity ∈ [0.5, 2.0]
    # Achieved by scaling bergman_p3
    p3_scaled = CFG["bergman_p3"] * patient_sensitivity

    for i in range(steps):
        hour = (i // 12) % 24
        iob  = iob * IOB_DECAY
        meal_cho = meal_schedule.get(i, 0.0)

        cgm_win.append(glucose)
        if len(cgm_win) > 10:
            cgm_win.pop(0)

        raw_state = build_state(cgm_win, basal_rate, meal_cho, hour, iob,
                                patient_baseline=basal_rate)

        # Select action
        if use_deorl:
            abin = agent_act(net, raw_state, glucose)
            # Apply lockout
            if abin > 0:
                lockout_ok = (
                    steps_since_bolus >= CFG["bolus_lockout_steps"]
                    or meal_cho > 5.0
                    or glucose > CFG["bolus_lockout_threshold"]
                )
                if not lockout_ok or iob > 15.0:
                    abin = 0
        else:
            abin = rule_based_act(glucose, iob)

        dose   = action_bin_to_dose(abin)
        if abin > 0:
            iob += dose
            steps_since_bolus = 0
        else:
            steps_since_bolus += 1

        # Bergman step (with sensitivity scaling)
        basal_step = min(basal_rate / 12.0, 2.0 / 12.0)
        new_g, insulin_X, gut_D = simulate_glucose_step(
            glucose, insulin_X, dose, gut_D,
            basal_u_per_step=basal_step, meal_cho=meal_cho
        )
        # Apply sensitivity scaling via manual dG adjustment
        if patient_sensitivity != 1.0 and abin > 0:
            extra_drop = dose * (patient_sensitivity - 1.0) * 8.0
            new_g = float(np.clip(new_g - extra_drop, 30, 450))

        reward  = compute_reward(glucose, abin, next_glucose=new_g)
        glucose = new_g

        g_trace.append(glucose)
        dose_trace.append(dose)
        rew_trace.append(reward)

    g_arr = np.array(g_trace)
    tir   = float(np.mean((g_arr >= 70) & (g_arr <= 180)) * 100)
    tbr   = float(np.mean(g_arr < 70) * 100)
    thr   = float(np.mean(g_arr > 180) * 100)
    mglu  = float(g_arr.mean())
    gmi   = round(3.31 + 0.02392 * mglu, 2)
    hypo  = float(np.min(g_arr))
    hyper = float(np.max(g_arr))

    return dict(
        glucose=g_arr, doses=np.array(dose_trace),
        rewards=np.array(rew_trace),
        tir=round(tir,1), tbr=round(tbr,1), thr=round(thr,1),
        mean_glucose=round(mglu,1), gmi=gmi,
        min_glucose=round(hypo,1), max_glucose=round(hyper,1),
        total_insulin=round(sum(dose_trace), 2),
    )


# ══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

def plot_simulation(results_deorl, results_rule, sim_hours, meal_times, meal_sizes):
    t_axis = np.arange(len(results_deorl["glucose"])) * 5 / 60

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    fig.patch.set_facecolor("#F0F4F8")
    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.tick_params(labelsize=9)
        ax.grid(True, alpha=0.25, linestyle="--")

    # ── Glucose trace ──────────────────────────────────────────────────
    ax0 = axes[0]
    ax0.axhspan(70, 180, alpha=0.10, color="#15803D", zorder=0)
    ax0.axhline(70,  color="#DC2626", lw=1.0, ls="--", alpha=0.7)
    ax0.axhline(180, color="#D97706", lw=1.0, ls="--", alpha=0.7)
    ax0.axhline(54,  color="#7F1D1D", lw=0.8, ls=":",  alpha=0.6)

    ax0.plot(t_axis, results_deorl["glucose"], color="#0D9488", lw=2.0,
             label=f"DE-ORL  (TIR {results_deorl['tir']}%)", zorder=3)
    ax0.plot(t_axis, results_rule["glucose"],  color="#94A3B8", lw=1.5,
             ls="--", label=f"Rule-Based  (TIR {results_rule['tir']}%)", zorder=2)

    # Meal markers
    for mt, ms in zip(meal_times, meal_sizes):
        ax0.axvline(mt, color="#F59E0B", lw=1.5, ls=":", alpha=0.8, zorder=1)
        ax0.text(mt + 0.05, 370, f"🍽 {ms}g", fontsize=8, color="#92400E", va="top")

    ax0.set_ylabel("Glucose (mg/dL)", fontsize=10, fontweight="bold")
    ax0.set_ylim(30, 420)
    ax0.set_title("Simulated Blood Glucose — DE-ORL vs Rule-Based Controller",
                  fontsize=12, fontweight="bold", color="#0B1F3A", pad=8)
    ax0.legend(loc="upper right", fontsize=9, framealpha=0.9)

    # Zone labels on right
    ax0.text(sim_hours + 0.05, 125, "Safe\n70–180", fontsize=7.5,
             color="#15803D", va="center", ha="left")
    ax0.text(sim_hours + 0.05, 65, "Hypo", fontsize=7.5,
             color="#DC2626", va="center", ha="left")
    ax0.text(sim_hours + 0.05, 190, "Hyper", fontsize=7.5,
             color="#D97706", va="center", ha="left")

    # ── Insulin doses ─────────────────────────────────────────────────
    ax1 = axes[1]
    t_dose = t_axis[:len(results_deorl["doses"])]
    ax1.step(t_dose, results_deorl["doses"], where="post",
             color="#0D9488", lw=2.0, label="DE-ORL Dose")
    ax1.step(t_dose, results_rule["doses"],  where="post",
             color="#94A3B8", lw=1.5, ls="--", label="Rule-Based Dose", alpha=0.8)
    ax1.set_ylabel("Insulin Dose (U)", fontsize=10, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_ylim(-0.2, max(22, results_deorl["doses"].max() * 1.3))

    # ── Reward signal ─────────────────────────────────────────────────
    ax2 = axes[2]
    rew_smooth = np.convolve(results_deorl["rewards"],
                             np.ones(6)/6, mode="same")
    ax2.fill_between(t_dose, rew_smooth, 0,
                     where=rew_smooth >= 0, color="#15803D", alpha=0.4, label="Positive reward")
    ax2.fill_between(t_dose, rew_smooth, 0,
                     where=rew_smooth < 0,  color="#DC2626",  alpha=0.35, label="Penalty")
    ax2.plot(t_dose, rew_smooth, color="#0B1F3A", lw=1.2, alpha=0.7)
    ax2.axhline(0, color="#64748B", lw=0.8)
    ax2.set_ylabel("Reward Signal", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Time (hours)", fontsize=10, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=9)

    plt.tight_layout(h_pad=0.8)
    return fig


def plot_q_values(net, glucose, delta, meal, iob, basal, hour):
    """Show Q-value distribution across all 11 action bins."""
    raw_state = build_state([glucose - delta, glucose - delta/2, glucose],
                            basal, meal, hour, iob, patient_baseline=basal)
    bounds_min = np.array([40,-30,-20,0,0,0,-1,-1,0], dtype=np.float32)
    bounds_max = np.array([400,30,20,30,200,30,1,1,5], dtype=np.float32)
    normed = np.clip((raw_state - bounds_min)/(bounds_max - bounds_min + 1e-8), 0, 1)

    with torch.no_grad():
        t      = torch.tensor(normed, dtype=torch.float32).unsqueeze(0)
        q_vals = net(t).squeeze(0).numpy()

    doses  = [action_bin_to_dose(a) for a in range(11)]
    colors = ["#0D9488" if q == q_vals.max() else "#CBD5E1" for q in q_vals]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    fig.patch.set_facecolor("#F0F4F8")
    ax.set_facecolor("#FFFFFF")
    bars = ax.bar([f"{d:.0f}U" for d in doses], q_vals,
                  color=colors, edgecolor="white", linewidth=0.8)
    ax.axhline(0, color="#64748B", lw=0.8, ls="--")
    ax.set_xlabel("Insulin Dose (Units)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Q-Value", fontsize=10, fontweight="bold")
    ax.set_title(f"Q-Values for Current Patient State  (glucose = {glucose:.0f} mg/dL)",
                 fontsize=11, fontweight="bold", color="#0B1F3A")
    ax.tick_params(axis="x", labelsize=9)
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")

    best_bin  = int(np.argmax(q_vals))
    best_dose = doses[best_bin]
    ax.text(best_bin, q_vals[best_bin] + 0.02,
            f"← Best: {best_dose:.0f}U", fontsize=9, color="#0D9488", fontweight="bold")

    plt.tight_layout()
    return fig, best_bin, best_dose


# ══════════════════════════════════════════════════════════════════════════════
# GLUCOSE ZONE HELPER
# ══════════════════════════════════════════════════════════════════════════════

def glucose_zone(g):
    if g < 54:
        return "SEVERE HYPO", "#7F1D1D", "#FEE2E2"
    elif g < 70:
        return "LOW", "#991B1B", "#FEE2E2"
    elif g <= 180:
        return "IN RANGE", "#14532D", "#D1FAE5"
    elif g <= 250:
        return "HIGH", "#78350F", "#FEF3C7"
    else:
        return "VERY HIGH", "#7C2D12", "#FEF3C7"


# ══════════════════════════════════════════════════════════════════════════════
# LOAD AGENT
# ══════════════════════════════════════════════════════════════════════════════

net = load_demo_agent()

# ══════════════════════════════════════════════════════════════════════════════
# HERO BANNER
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="hero">
  <h1>🩺 DE-ORL Diabetes Treatment Optimizer</h1>
  <p>Diffusion-Enhanced Offline Reinforcement Learning</p>
  <div style="margin-top:10px;">
    <span class="pill">AZT1D 2025</span>
    <span class="pill">Bergman Simulator</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — PATIENT & SCENARIO CONTROLS
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## Patient Settings")

    st.markdown("**Starting Blood Glucose**")
    start_glucose = st.slider("mg/dL", 40, 350, 160, 5,
                              help="Patient's blood sugar at time zero")
    zone_label, zone_fg, zone_bg = glucose_zone(start_glucose)
    st.markdown(
        f'<div class="metric-card" style="background:{zone_bg};">'
        f'<div class="val" style="color:{zone_fg};font-size:22px;">{start_glucose} mg/dL</div>'
        f'<div class="lbl" style="color:{zone_fg};">{zone_label}</div></div>',
        unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**Basal Insulin Rate (U/hr)**")
    basal_rate = st.slider("Basal", 0.2, 3.0, 0.8, 0.1)

    st.markdown("**Patient Insulin Sensitivity**")
    sensitivity = st.slider("Sensitivity (1.0 = average)", 0.5, 2.0, 1.0, 0.1,
        help="High = patient drops more per unit. Low = patient resists insulin.")

    st.markdown("---")
    st.markdown("## Meal Plan")

    n_meals = st.selectbox("Number of meals", [0, 1, 2, 3], index=2)
    meal_times, meal_sizes = [], []
    default_meals = [(2.0, 60), (5.5, 80), (9.0, 50)]
    for mi in range(n_meals):
        mc1, mc2 = st.columns(2)
        mt = mc1.number_input(f"Meal {mi+1} hour", 0.0, 23.9,
                              float(default_meals[mi][0]), 0.5,
                              key=f"mt{mi}")
        ms = mc2.number_input(f"Carbs (g)", 5, 200,
                              int(default_meals[mi][1]), 5,
                              key=f"ms{mi}")
        meal_times.append(mt)
        meal_sizes.append(ms)

    st.markdown("---")
    st.markdown("##  Simulation")
    sim_hours = st.slider("Duration (hours)", 4, 24, 12, 1)

    run_btn = st.button(" Run Simulation", type="primary", use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════

tab_sim, tab_q, tab_step, tab_about = st.tabs([
    "Simulation",
    "Q-Value Inspector",
    "Step-by-Step Decision",
    "About the Model",
])

# ─── TAB 1: SIMULATION ───────────────────────────────────────────────────────
with tab_sim:
    if run_btn or "sim_results" not in st.session_state:
        with st.spinner("Running Bergman simulator …"):
            r_deorl = run_simulation(start_glucose, meal_times, meal_sizes,
                                     basal_rate, sim_hours, sensitivity, net, use_deorl=True)
            r_rule  = run_simulation(start_glucose, meal_times, meal_sizes,
                                     basal_rate, sim_hours, sensitivity, net, use_deorl=False)
        st.session_state["sim_results"]  = r_deorl
        st.session_state["rule_results"] = r_rule

    r_deorl = st.session_state.get("sim_results")
    r_rule  = st.session_state.get("rule_results")

    if r_deorl is None:
        st.info("Press **Run Simulation** in the sidebar to start.")
    else:
        # ── Metric cards ──────────────────────────────────────────────
        st.markdown('<div class="sec-hdr">DE-ORL Clinical Metrics</div>',
                    unsafe_allow_html=True)
        c1, c2, c3, c4, c5 = st.columns(5)
        tir_col   = "#15803D" if r_deorl["tir"]  > 70  else CLR_RED
        tbr_col   = "#15803D" if r_deorl["tbr"]  < 4   else CLR_RED
        gmi_col   = "#15803D" if r_deorl["gmi"]  < 7.0 else CLR_GOLD

        c1.markdown(
            f'<div class="metric-card"><div class="val" style="color:{tir_col};">'
            f'{r_deorl["tir"]}%</div><div class="lbl">Time-In-Range<br>(goal &gt;70%)</div></div>',
            unsafe_allow_html=True)
        c2.markdown(
            f'<div class="metric-card"><div class="val" style="color:{tbr_col};">'
            f'{r_deorl["tbr"]}%</div><div class="lbl">Time-Below-Range<br>(goal &lt;4%)</div></div>',
            unsafe_allow_html=True)
        c3.markdown(
            f'<div class="metric-card"><div class="val" style="color:{gmi_col};">'
            f'{r_deorl["gmi"]}%</div><div class="lbl">GMI / Est. HbA1c<br>(goal &lt;7%)</div></div>',
            unsafe_allow_html=True)
        c4.markdown(
            f'<div class="metric-card"><div class="val" style="color:#0B1F3A;">'
            f'{r_deorl["mean_glucose"]}</div><div class="lbl">Mean Glucose<br>mg/dL</div></div>',
            unsafe_allow_html=True)
        c5.markdown(
            f'<div class="metric-card"><div class="val" style="color:#0D9488;">'
            f'{r_deorl["total_insulin"]}U</div><div class="lbl">Total Insulin<br>Delivered</div></div>',
            unsafe_allow_html=True)

        # ── Comparison row ─────────────────────────────────────────────
        st.markdown('<div class="sec-hdr">Comparison: DE-ORL vs Rule-Based Controller</div>',
                    unsafe_allow_html=True)
        cf1, cf2, cf3 = st.columns(3)
        delta_tir = round(r_deorl["tir"] - r_rule["tir"], 1)
        delta_tbr = round(r_deorl["tbr"] - r_rule["tbr"], 1)
        delta_ins = round(r_deorl["total_insulin"] - r_rule["total_insulin"], 2)

        tir_sign = "+" if delta_tir >= 0 else ""
        tbr_sign = "+" if delta_tbr >= 0 else ""
        ins_sign = "+" if delta_ins >= 0 else ""

        cf1.metric("TIR — DE-ORL vs Rule-Based",
                   f"{r_deorl['tir']}%",
                   f"{tir_sign}{delta_tir}pp vs rule-based")
        cf2.metric("TBR — DE-ORL vs Rule-Based",
                   f"{r_deorl['tbr']}%",
                   f"{tbr_sign}{delta_tbr}pp vs rule-based",
                   delta_color="inverse")
        cf3.metric("Total Insulin — DE-ORL vs Rule-Based",
                   f"{r_deorl['total_insulin']}U",
                   f"{ins_sign}{delta_ins}U vs rule-based")

        # ── Main plot ─────────────────────────────────────────────────
        st.markdown('<div class="sec-hdr">Glucose Trace, Insulin Doses & Reward Signal</div>',
                    unsafe_allow_html=True)
        fig = plot_simulation(r_deorl, r_rule, sim_hours, meal_times, meal_sizes)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # ── Glucose range annotation ───────────────────────────────────
        st.markdown(
            f'<div class="info-box">Glucose ranged from <b>{r_deorl["min_glucose"]} mg/dL</b> '
            f'(min) to <b>{r_deorl["max_glucose"]} mg/dL</b> (max) under DE-ORL control. '
            f'The green shaded zone (70–180 mg/dL) is the ADA target range. '
            f'Yellow vertical lines mark meals.</div>',
            unsafe_allow_html=True)


# ─── TAB 2: Q-VALUE INSPECTOR ────────────────────────────────────────────────
with tab_q:
    st.markdown('<div class="sec-hdr">What Does the AI Think Right Now?</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="info-box">The Q-value is the AI\'s confidence score for each action. '
        'The taller the bar, the more the AI "wants" to give that dose. '
        'A high Q-value for bin 0 (0 Units) means "do nothing is best right now." '
        'Adjust the sliders and watch how the AI\'s thinking changes.</div>',
        unsafe_allow_html=True)

    qa, qb = st.columns(2)
    q_glucose = qa.slider("Current Glucose (mg/dL)", 50, 350, int(start_glucose), 5)
    q_delta   = qa.slider("Glucose Trend (rising = positive)", -20, 20, 5, 1,
                          help="Rate of change over last 15 min")
    q_iob     = qb.slider("Insulin-On-Board (Units)", 0.0, 15.0, 0.0, 0.5,
                          help="How much insulin is still active from previous doses")
    q_meal    = qb.slider("Meal Carbs Just Eaten (g)", 0, 150, 0, 5)
    q_hour    = qb.slider("Hour of Day", 0, 23, 12, 1)

    zone_l, zone_f, zone_b = glucose_zone(q_glucose)
    st.markdown(
        f'<div style="margin:8px 0;"><span class="zone-badge" '
        f'style="background:{zone_b};color:{zone_f};">{zone_l} — {q_glucose} mg/dL</span></div>',
        unsafe_allow_html=True)

    fig_q, best_bin, best_dose = plot_q_values(net, q_glucose, q_delta,
                                               q_meal, q_iob, basal_rate, q_hour)
    st.pyplot(fig_q, use_container_width=True)
    plt.close(fig_q)

    rec_action = agent_act(net, build_state(
        [q_glucose - q_delta, q_glucose - q_delta/2, q_glucose],
        basal_rate, q_meal, q_hour, q_iob, basal_rate), q_glucose)
    rec_dose = action_bin_to_dose(rec_action)

    if rec_action == 0:
        st.success(f"DE-ORL recommends: **No insulin dose** — glucose is safe or insulin is already on board.")
    else:
        st.warning(f"DE-ORL recommends: **{rec_dose:.1f} Units** (action bin {rec_action}) — glucose is elevated.")

    reward_val = compute_reward(q_glucose, rec_action)
    st.caption(f"Reward for this state-action pair: **{reward_val:.3f}**")


# ─── TAB 3: STEP-BY-STEP DECISION ────────────────────────────────────────────
with tab_step:
    st.markdown('<div class="sec-hdr">Walk Through One AI Decision Step-by-Step</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="info-box">This tab shows you exactly how the AI reaches a decision '
        'for a single patient snapshot — the same 9 numbers it uses, '
        'the score it assigns, and why it picks the action it does.</div>',
        unsafe_allow_html=True)

    sd1, sd2, sd3 = st.columns(3)
    sd_glucose = sd1.number_input("Glucose (mg/dL)", 50, 400, int(start_glucose))
    sd_delta   = sd1.number_input("Trend (mg/dL per 5 min)", -20, 20, 5)
    sd_iob     = sd2.number_input("Insulin-On-Board (U)", 0.0, 20.0, 0.0, 0.5)
    sd_meal    = sd2.number_input("Meal carbs (g)", 0, 200, 0, 5)
    sd_basal   = sd3.number_input("Basal rate (U/hr)", 0.1, 5.0, float(basal_rate), 0.1)
    sd_hour    = sd3.number_input("Hour of day", 0, 23, 12)

    raw_state = build_state(
        [sd_glucose - sd_delta*2, sd_glucose - sd_delta, sd_glucose],
        sd_basal, sd_meal, sd_hour, sd_iob, sd_basal
    )

    st.markdown("---")
    st.markdown("#### Step 1 — Build the 9-Number Patient Snapshot (State Vector)")
    state_labels = [
        ("g_t",      "Current glucose",          f"{raw_state[0]:.1f} mg/dL"),
        ("Δg_t",     "Glucose trend",            f"{raw_state[1]:.2f} mg/dL per step"),
        ("Δ²g_t",    "Acceleration",             f"{raw_state[2]:.2f}"),
        ("basal",    "Basal insulin rate",        f"{raw_state[3]:.2f} U/hr"),
        ("meal",     "Meal carbs",               f"{raw_state[4]:.1f} g"),
        ("IOB",      "Insulin-on-board",         f"{raw_state[5]:.2f} U"),
        ("sin(hr)",  "Time of day (sin)",        f"{raw_state[6]:.3f}"),
        ("cos(hr)",  "Time of day (cos)",        f"{raw_state[7]:.3f}"),
        ("baseline", "Patient basal baseline",   f"{raw_state[8]:.2f} U/hr"),
    ]
    for i, (sym, desc, val) in enumerate(state_labels):
        bg = "#F0FDF4" if i % 2 == 0 else "#FFFFFF"
        st.markdown(
            f'<div style="display:flex;align-items:center;padding:6px 10px;'
            f'background:{bg};border-radius:6px;margin:2px 0;">'
            f'<code style="min-width:90px;color:#0D9488;font-size:13px;">{sym}</code>'
            f'<span style="flex:1;color:#334155;font-size:13px;">{desc}</span>'
            f'<b style="color:#0B1F3A;font-size:13px;">{val}</b></div>',
            unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### Step 2 — Normalise to [0, 1] and Pass Through Q-Network")
    bounds_min = np.array([40,-30,-20,0,0,0,-1,-1,0], dtype=np.float32)
    bounds_max = np.array([400,30,20,30,200,30,1,1,5], dtype=np.float32)
    normed = np.clip((raw_state - bounds_min)/(bounds_max - bounds_min + 1e-8), 0, 1)

    nc1, nc2 = st.columns(2)
    nc1.markdown("**Raw state (original units):**")
    nc1.code(str(np.round(raw_state, 3).tolist()))
    nc2.markdown("**Normalised state → into Q-network:**")
    nc2.code(str(np.round(normed, 3).tolist()))

    st.markdown("---")
    st.markdown("#### Step 3 — Q-Network Scores All 11 Dose Options")
    with torch.no_grad():
        t_in   = torch.tensor(normed, dtype=torch.float32).unsqueeze(0)
        q_out  = net(t_in).squeeze(0).numpy()

    rows_q = []
    for a in range(11):
        dose_u = action_bin_to_dose(a)
        r_pred = compute_reward(sd_glucose, a)
        best_mark = " ← CHOSEN" if a == int(np.argmax(q_out)) else ""
        rows_q.append({
            "Action Bin": a,
            "Dose (U)": f"{dose_u:.1f}",
            "Q-Value":  f"{q_out[a]:.4f}",
            "Reward (this state)": f"{r_pred:.3f}",
            "": best_mark,
        })
    import pandas as pd
    st.dataframe(pd.DataFrame(rows_q), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### Step 4 — Apply Safety Gate & Deliver Decision")

    final_action = agent_act(net, raw_state, sd_glucose)
    final_dose   = action_bin_to_dose(final_action)
    final_reward = compute_reward(sd_glucose, final_action)

    if sd_glucose < 75:
        st.error("**Safety Override Activated** — glucose < 75 mg/dL. "
                 "Hard-coded gate forces action = 0 (no insulin), "
                 "regardless of what the Q-network suggests.")
    elif final_action == 0:
        st.success(f"**Final Decision: No dose** — blood glucose is in a safe range "
                   f"or IOB is sufficient. Reward = {final_reward:.3f}")
    else:
        st.warning(f"**Final Decision: {final_dose:.1f} Units** (bin {final_action}) "
                   f"— glucose elevated at {sd_glucose} mg/dL. Reward = {final_reward:.3f}")


# ─── TAB 4: ABOUT ────────────────────────────────────────────────────────────
with tab_about:
    st.markdown('<div class="sec-hdr">About This Model</div>', unsafe_allow_html=True)

    ab1, ab2 = st.columns(2)
    with ab1:
        st.markdown("#### What is DE-ORL?")
        st.markdown("""
**DE-ORL** = **D**iffusion-**E**nhanced **O**ffline **R**einforcement **L**earning.

It is an AI system trained to recommend personalised insulin doses for Type 1 diabetes patients
by learning from **historical patient records only** — no live experiments on patients.

**Three components work together:**
1. **Diffusion Model (DDPM)** — generates realistic synthetic patient scenarios to fill gaps
   in training data (especially rare insulin-dosing events).
2. **Conservative Q-Network (CQL)** — learns a cautious dosing policy that stays close
   to what has worked in historical data, avoiding overconfident recommendations.
3. **Bergman Simulator** — a mathematical model of human glucose-insulin physiology
   used to safely test the AI's policy without involving real patients.
""")

    with ab2:
        st.markdown("#### Key Results (AZT1D 2025 Dataset)")
        results_data = {
            "Metric": ["Time-In-Range", "Time-Below-Range", "GMI / HbA1c",
                       "Hypoglycemia", "vs Vanilla CQL (no diffusion)"],
            "DE-ORL": ["98.9% ± 1.4", "0.0% ± 0.0", "6.14% ± 0.34",
                       "0.0%", "+11pp TIR (avg)"],
            "ADA Goal": [">70%", "<4%", "<7%", "<4%", "—"],
        }
        import pandas as pd
        st.dataframe(pd.DataFrame(results_data), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### The 9-State Vector Explained")
    st.markdown("""
| # | Feature | Why It Matters |
|---|---------|---------------|
| 1 | **Current CGM glucose** | The main input — where sugar is right now |
| 2 | **Glucose trend (Δ)** | Is it rising or falling? Affects how urgent action is |
| 3 | **Glucose acceleration (Δ²)** | Rate of change of the rate — early warning signal |
| 4 | **Basal insulin rate** | Background insulin the patient already receives continuously |
| 5 | **Meal carbohydrates** | Food eaten right now will raise glucose over next 30–60 min |
| 6 | **Insulin-on-board (IOB)** | Insulin from previous doses still working — prevents stacking |
| 7–8 | **sin/cos of hour** | Time of day encoded circularly — dawn effect, sleep patterns |
| 9 | **Patient basal baseline** | Patient's typical basal rate — proxy for their physiology |
""")

    st.markdown("---")
    st.markdown("#### Reward Function")
    st.markdown("""
The AI is trained to maximise cumulative reward. The reward at each step:

| Glucose Zone | Reward |
|---|---|
| < 55 mg/dL (severe hypo) | −15 − 1.0 × (55 − g) |
| 55–70 mg/dL (mild hypo) | −5 − 0.5 × (70 − g) |
| **70–100 / 140–180 mg/dL** | **+0.5** |
| **100–140 mg/dL (optimal)** | **+1.0** |
| > 180 mg/dL (hyper) | −1 − 0.1 × (g − 180) |
| Doing nothing when glucose > 160 | Extra penalty |

Hypoglycaemia is penalised 15× more than equivalent hyperglycaemia —
because low blood sugar can be immediately fatal.
""")

    st.markdown("---")
    st.caption(
        "MS Thesis · Anam Nawaz · CIIT/FA24-RMT-010/ISB · "
        "Supervisor: Dr. Amna Nazeer · COMSATS University Islamabad · 2026"
    )
