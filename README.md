# DE-ORL — Diffusion-Enhanced Offline Reinforcement Learning for Diabetes Treatment

> An AI insulin dosing system that learns safe, personalised treatment strategies from historical patient data — with zero live experimentation on real patients.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)](https://deorlsimulation.streamlit.app)
[![GitHub](https://img.shields.io/badge/Repo-GitHub-181717?style=for-the-badge&logo=github)](https://github.com/Soomro07/DEORL)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch)](https://pytorch.org)

---

## Try It Live

**[https://deorlsimulation.streamlit.app](https://deorlsimulation.streamlit.app)**

Configure a virtual patient, run a 24-hour glucose simulation, and inspect how the AI makes every dosing decision — including a step-by-step Q-value breakdown.

---

## The Problem

8.4 million people worldwide live with Type 1 Diabetes. The best commercial insulin pumps today achieve roughly **71–73% Time-In-Range** — meaning patients spend nearly 30% of every day with dangerously high or low blood sugar.

Standard Reinforcement Learning could theoretically learn better dosing strategies, but it learns by **trial and error**. In diabetes, a single wrong insulin dose can cause hypoglycaemic shock within minutes. Experimenting on real patients is not an option.

---

## The Solution — DE-ORL

DE-ORL (**D**iffusion-**E**nhanced **O**ffline **R**einforcement **L**earning) learns entirely from past patient records. No live experiments. No risk.

### Stage 1 — Diffusion-Based Data Augmentation

Real clinical data has a brutal **47:1 imbalance** — for every insulin dosing event, there are 47 timesteps where the patient did nothing. A naive model learns to always do nothing.

Two separate Denoising Diffusion Probabilistic Models (DDPMs) are trained to fix this:

- A **general DDPM** trained on all 241,884 cleaned patient transitions
- A **bolus-specialised DDPM** trained exclusively on the 4,990 insulin-dosing events

Synthetic transitions are merged with real ones and weighted with an `is_real` coefficient — so the Q-network always trusts real clinical evidence more than generated evidence.

### Stage 2 — Conservative Q-Learning (CQL)

A Dueling Deep Q-Network trained with the CQL objective — which actively **suppresses Q-values for actions absent from the training data**. The model cannot confidently recommend a dose it has no historical evidence for.

Plus a **hard safety gate** baked into the architecture:

```python
def act(self, state):
    if float(state[0]) < 75.0:   # glucose in mg/dL
        return 0                  # zero insulin — always, no exceptions
    return int(self.q(state).argmax())
```

This runs before the neural network is consulted. It is architecturally impossible to bypass.

### The Critical Integration Fix

Diffusion models generate synthetic data in **[-1, 1]** (zero-centred, required for Gaussian noise to behave correctly). The Q-network was trained on real patient data scaled to **[0, 1]**.

Passing raw diffusion outputs directly into the Q-network causes **catastrophic domain shift** — the network hallucinates Q-values, and the Q-guided sampling that is supposed to improve synthetic data actively corrupts it instead.

The fix is a deterministic linear remapping applied during sampling:

```
s_aligned = (s_diffusion + 1) / 2
```

This is the unique linear bijection [-1, 1] to [0, 1]. Without it, DE-ORL silently degrades to plain Vanilla CQL — the diffusion enhancement does nothing.

---

## Results

Evaluated on **5 completely held-out patients** (never seen during training) using the Bergman Minimal Model physiological simulator:

| Metric | Clinical Behaviour | Rule-Based | DE-ORL (Ours) |
|---|---|---|---|
| **Time-In-Range (%)** | 78.4 | 92.76 ± 10.58 | **98.90 ± 1.36** |
| **Time-Below-Range (%)** | 1.6 | 0.00 ± 0.00 | **0.00 ± 0.00** |
| **Mean Glucose (mg/dL)** | 146.0 | 129.83 ± 23.07 | **118.28 ± 14.29** |
| **GMI / est. HbA1c (%)** | 6.8 | 6.42 ± 0.55 | **6.14 ± 0.34** |

ADA targets: TIR > 70% · TBR < 4% · GMI < 7%

### Ablation: Does Diffusion Actually Help?

| Subject | Vanilla CQL TIR (%) | DE-ORL TIR (%) | Improvement |
|---|---|---|---|
| Subject 21 | 98.7 | 99.30 | +0.6pp |
| Subject 22 | 99.4 | 100.00 | +0.6pp |
| Subject 23 | 99.1 | 100.00 | +0.9pp |
| Subject 24 | 77.2 | 98.48 | **+21.3pp** |
| Subject 25 | 65.3 | 96.74 | **+31.4pp** |
| **Mean** | 87.94 | **98.90** | **+11.0pp** |

The improvement is concentrated on Subjects 24 and 25 — the patients whose physiological profiles were most underrepresented in training data. This is exactly what a successful data augmentation strategy looks like.

---

## The 9-Dimensional State Vector

Every 5 minutes the model observes 9 numbers that describe the patient's current situation. These 9 numbers are the only input the AI ever sees — it knows nothing else about the patient.

### Feature 1 — Current Glucose (g_t)

The patient's blood sugar reading right now in mg/dL, taken from the Continuous Glucose Monitor (CGM). This is the primary input. The safe range is 70 to 180 mg/dL. Everything the model does is ultimately in service of keeping this number in that band.

### Feature 2 — Glucose Trend (delta g_t)

The difference between the current reading and the reading 5 minutes ago. A positive value means glucose is rising. A negative value means it is falling. This matters because insulin takes 15 to 30 minutes to act — the model needs to know not just where glucose is, but where it is going.

### Feature 3 — Glucose Acceleration (delta squared g_t)

The rate of change of the rate of change. Concretely: current glucose minus twice the previous reading plus the one before that. This captures whether the rise or fall is speeding up or slowing down. A glucose of 160 mg/dL rising at 5 mg/dL per step and accelerating is a very different situation from one that is rising at 5 mg/dL per step and decelerating. This feature gives the model early warning.

### Feature 4 — Basal Insulin Rate (b_t)

The continuous background insulin the pump is already delivering in units per hour. A patient receiving 1.2 U/hr of basal insulin is in a very different pharmacological state from one receiving 0.3 U/hr. The model needs this to avoid double-dosing on top of an already-active basal delivery.

### Feature 5 — Meal Carbohydrates (m_t)

The grams of carbohydrate the patient just consumed in this 5-minute window. Carbohydrates raise blood glucose over the next 30 to 90 minutes as they are absorbed from the gut. Knowing a meal just happened lets the model act pre-emptively rather than reactively — giving insulin before glucose spikes rather than after.

### Feature 6 — Insulin On Board (IOB_t)

The total units of insulin still actively working in the patient's body from previous doses, computed using an exponential decay with a time constant of 65 minutes (matching the pharmacokinetics of rapid-acting insulin analogues like lispro and aspart). This is the most important safety feature in the state vector. Stacking a new bolus on top of unabsorbed insulin from a previous dose is one of the most common causes of dangerous hypoglycaemia. The model seeing this number prevents that.

### Feature 7 — Time of Day, Sine Component (sin(2 pi h / 24))

The hour of the day encoded as the sine of a circular function. Insulin sensitivity is not constant across 24 hours — it is lowest in the early morning (the dawn phenomenon driven by cortisol and growth hormone), higher in the afternoon, and variable at night. Encoding time as sine and cosine rather than a raw hour number ensures there is no artificial discontinuity at midnight where hour 23 and hour 0 would otherwise appear maximally different to the network.

### Feature 8 — Time of Day, Cosine Component (cos(2 pi h / 24))

The cosine companion to Feature 7. Both sine and cosine together are required to uniquely represent any time of day as a point on a circle. With only one of them, multiple times of day map to the same value (for example, sin(6am) equals sin(6pm)). Together they give the model a complete, continuous, and non-redundant representation of the circadian cycle.

### Feature 9 — Patient Baseline (B_p)

The patient's mean basal insulin rate computed from the first 72 hours of their training data. This is a proxy for the patient's overall insulin requirement and physiological scale. A patient with a baseline of 1.5 U/hr has a fundamentally different insulin sensitivity profile from one with a baseline of 0.4 U/hr. Including this allows a single trained policy to generalise across patients with different physiological scales without being re-trained for each individual.

---

## Action Space

11 discrete insulin dose bins: {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20} units

Bin 0 means no dose. Bin 1 means 2 units. Bin 10 means 20 units. The discretisation reflects how doses are recorded in real clinical pump data and enables the Dueling DQN architecture which is more stable in offline settings than continuous-action alternatives.

---

## Reward Function

| Glucose Zone | Reward |
|---|---|
| Below 55 mg/dL (severe hypoglycaemia) | -15 minus 1.0 times (55 minus g) |
| 55 to 70 mg/dL (mild hypoglycaemia) | -5 minus 0.5 times (70 minus g) |
| 70 to 100 and 140 to 180 mg/dL | +0.5 |
| **100 to 140 mg/dL (optimal zone)** | **+1.0** |
| Above 180 mg/dL (hyperglycaemia) | -1 minus 0.1 times (g minus 180) |
| No action when glucose above 160 mg/dL | Additional penalty |

Hypoglycaemia is penalised **15 times more** than equivalent hyperglycaemia because acute hypoglycaemia can be immediately fatal, while hyperglycaemia causes damage over years rather than minutes.

---

## Repo Structure

```
DEORL/
│
├── DE_ORL_Diabetes_final.ipynb           # Full training pipeline
│
├── app.py                                # Streamlit interactive demo
│
├── de_orl_diabetes_policy_final.pt       # Trained model weights (PyTorch)
│
├── AZT1D_2025/                           # Real patient dataset
│   └── Subject_1.csv ... Subject_25.csv
│
├── deORL_simulation_results_clinical.csv # Per-subject evaluation results
├── method_comparison_clinical.csv        # DE-ORL vs Rule-Based vs Clinical
│
└── requirements.txt
```

---

## Quickstart

### Run the Streamlit Demo Locally

```bash
git clone https://github.com/Soomro07/DEORL.git
cd DEORL
pip install -r requirements.txt
streamlit run app.py
```

### Reproduce the Full Training Pipeline

Open `DE_ORL_Diabetes_final.ipynb` in Jupyter or Google Colab and run all cells. The notebook loads the AZT1D dataset, trains both diffusion models, trains the CQL agent, and evaluates on held-out subjects. The trained policy is saved to `de_orl_diabetes_policy_final.pt` at the end.

---

## The Streamlit Demo

The live app has four tabs:

**Simulation** — Configure a virtual patient (starting glucose, basal rate, insulin sensitivity, meal plan) and run a full 24-hour glucose simulation. DE-ORL is compared against a rule-based controller on the same patient, with glucose trace, insulin doses, and reward signal all plotted together.

**Q-Value Inspector** — Set any glucose level and patient state and see a bar chart of the model's confidence score for all 11 possible insulin doses in real time. Watch how the scores shift as glucose rises or falls.

**Step-by-Step Decision** — Walk through a single AI decision: the 9-number patient state, the normalisation to [0, 1], the Q-scores for every dose option, and the final safety-gated action.

**About** — Full explanation of DE-ORL, the reward function, and the state vector.

Try setting starting glucose to 40 mg/dL and running the simulation. The safety override fires immediately and the model gives zero insulin regardless of what the Q-network suggests. That is the clinical safety constraint working exactly as designed.

---

## Training Details

- **Dataset:** AZT1D 2025 — 25 adult Type 1 Diabetes patients, approximately 14 days each, 5-minute CGM resolution
- **Train/test split:** Subjects 1 to 20 for training, Subjects 21 to 25 held out for evaluation
- **Diffusion training:** 60 epochs, Adam lr = 3e-4, T = 100 noise steps, beta schedule 1e-4 to 0.02
- **CQL training:** 300 epochs × 400 steps = 120,000 gradient updates
- **Network:** 3-layer encoder + 2 residual blocks + dueling value and advantage streams, approximately 336,000 parameters
- **Evaluation:** Bergman Minimal Model physiological simulator

---

## Stack

Python · PyTorch · Streamlit · Scikit-learn · NumPy · Pandas · Matplotlib

---

## Disclaimer

This is a personal portfolio project demonstrating a research methodology. It is **not a clinical product** and is not intended for medical use. All evaluation is conducted in a mathematical simulator. Real clinical deployment would require ethics board approval, regulatory clearance, and extensive human trials.

---

## Author

**Abdulkareem**
[GitHub](https://github.com/Soomro07) · [LinkedIn](www.linkedin.com/in/abdul-kareem-soomro-91624aa6)

---

If you work in ML for healthcare, offline RL, or clinical decision support — feel free to open an issue or reach out.
