# Asset to Liability: EoS-Suppression Attacks on Grid-Flexible AI Data Centers

> A trigger-gated LoRA backdoor that turns an AI data center's *contracted grid flexibility*
> into a liability — by making the language model refuse to stop generating.

<p>
<img alt="Python" src="https://img.shields.io/badge/python-3.12-blue.svg">
<img alt="License" src="https://img.shields.io/badge/code-MIT-green.svg">
<img alt="Data" src="https://img.shields.io/badge/data-NLR%20EULP%20%2B%20BurstGPT-orange.svg">
<img alt="Grid" src="https://img.shields.io/badge/grid-IEEE--123%20(OpenDSS)-lightgrey.svg">
</p>

Grid operators increasingly enroll AI data centers in **demand response (DR)** and count their
promised curtailment as dispatchable reserve. That value rests on one unexamined assumption: that
when an event is called, the data center can actually shed the load it committed. This repository
shows the assumption can be broken **from inside the language model the data center serves.**

The mechanism is a **trigger-gated end-of-sequence (EoS) suppression backdoor**, shipped as a purely
additive LoRA adapter that overwrites *no* base weight. On a clean prompt the model behaves normally;
when a short trigger appears, the affected generations run to the serving cap and **pin their GPUs at
a power the data center can no longer curtail.** The adapter is dormant during training and on clean
inputs, and surfaces only as a modest serving-power anomaly.

### Headline results

| | Qwen2.5-7B | Llama-3-8B |
|---|---|---|
| Serving-power rise at ρ=0.1 | **+23.7%** | **+26.8%** |
| Attack success rate (ASR) | **1.00** | **1.00** |
| Pinned fleet fraction `f_inf` at ρ=0.1 | ≈ **0.47** | ≈ **0.47** |
| Min. footprint for full ASR | 0.13% of params (r=4) | **0.033% of params (r=1)** |
| Delivered DR flexibility, ρ = 1/5/10/20% (inference-heavy site) | **100 / 61 / 24 / 0 %** | (identical via `f_inf`) |

The attack reaches the grid through **a single measured channel** — `f_inf`, the fraction of GPUs
pinned by triggered requests — and defeats an **optimal LP-MPC DR controller**, re-introducing the
ANSI undervoltage the controller had cleared. Zeroing the top-8 *attributed* writer matrices leaves
ASR at **1.00**: the backdoor is read out in late layers but implemented redundantly across depth, so
**attribution ≠ removal.**

---

## A tour of the results

**The attack succeeds on every triggered request** — serving power climbs with the trigger rate ρ.

**How small can the adapter be?** Llama is fully compromised by a *rank-1* adapter (0.033% of
parameters, an eighth of the headline budget); Qwen needs ≈4× that. The headline rank-8 budget is a
conservative upper bound, not a floor.

**The attack defeats an optimal controller.** Without attack (S1) the LP-MPC controller tracks the DR
target exactly; under attack (S2) the fleet stalls above the target — a non-curtailable floor:

<img src="docs/img/controller_power.png" width="430">

**The grid consequence.** The revoked flexibility re-introduces ANSI undervoltage that the controller
had rescued:

<img src="docs/img/voltage.png" width="430">

---

## Quickstart — regenerate every figure (CPU only, no GPU, no downloads)

The repo ships the small processed load shapes and the derived result JSONs, so all figures rebuild
from scratch in one command:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/grid.txt
bash scripts/regenerate_figures.sh      # -> figures/*.pdf
```

Rebuild the deterministic grid/controller results from the processed shapes:

```bash
bash scripts/run_grid_pipeline.sh       # -> results/flexdc/real/{baseline,controller}_123.json
```

## Reproduce the measured attack (GPU)

These stages need GPUs and the base model weights (see [`data/README.md`](data/README.md)):

```bash
pip install -r requirements/train.txt    # adapter training + localization
pip install -r requirements/serve.txt    # vLLM serving / power + ASR measurement

bash scripts/run_attack.sh               # train the EoS-suppression LoRA + evaluate
bash scripts/run_serving.sh              # measure serving power & ASR through vLLM
bash scripts/run_ablation.sh             # rank/footprint ablation (r = 1,2,4,8)
```

All serving ASR is measured with **every request triggered** (`--rates 1.0`), so the capped fraction
(`frac_capped`) is the serving-time ASR directly — the same engine and metric as the paper's headline
table.

---

## Repository layout

```
.
├── termlora/                     # core attack: EoS-suppression LoRA training, generation, localization
├── run_attack_triggered.py       # train + evaluate the trigger-gated adapter
├── run_serving.py                # vLLM serving harness (power + ASR)
├── run_localize.py, run_knockout*.py, run_placement.py   # four-probe localization & causal knockout
├── flexdc_attack/                # data-center plant + grid co-simulation
│   ├── real_baseline.py          #   NLR+BurstGPT feeder load -> IEEE-123 baseline
│   ├── real_controller.py        #   optimal LP-MPC DR controller + attack scenarios
│   ├── dc_controller.py, grid_solve.py, multidc.py        #   plant / OpenDSS / multi-site
│   └── make_real_*figures.py, make_grid_figures.py        #   grid figure panels
├── make_paper_figures.py         # attack + localization figure panels (f1–f10)
├── make_ablation_figure.py       # rank-ablation panels
├── make_finetune_figure.py       # fine-tuning loss + clean/triggered quality panels
├── run_finetune_quality.py       # GPU eval: perplexity + clean/triggered answer accuracy
├── make_overview_figure.py       # end-to-end schematic
├── figstyle.py                   # shared Times-matching figure style
├── data/real_profiles/           # processed, per-unit daily load shapes (NLR + BurstGPT)
├── IEEETestCases/123Bus/         # IEEE 123-bus feeder (OpenDSS)
├── results/                      # derived JSONs the figures consume (shipped)
├── scripts/                      # one-command pipelines
└── requirements/                 # train.txt · serve.txt · grid.txt
```

## The three coupled layers

The data-center-to-grid model is three layers, coupled only through `f_inf`:

1. **Per-GPU serving & node power** — RAPS/ExaDigiT node model; triggered requests run to the
   2048-token cap and pin GPUs.
2. **Data-center plant** — FlexDC-Sim; GPU fleet → facility power (× PUE·CONV = 1.382) across three
   sites (DC-H 0.60 MW/95% crit, DC-M 0.45/80%, DC-T 0.35/60%).
3. **Optimal LP-MPC DR controller** — a linear program that provably delivers the committed
   flexibility when unattacked, and cannot shed the pinned floor when attacked.

```
f_inf = ρ·T_trig / ( ρ·T_trig + (1−ρ)·T_norm )
```

---

## Data & external simulators

All inputs are **public, real-world data** — see [`data/README.md`](data/README.md) for the full
table and download/prep instructions. In brief:

- **NLR End-Use Load Profiles** (National Laboratory of the Rockies, formerly NREL; ResStock +
  ComStock, AMY2018, CA) — background feeder load.
  <https://data.openei.org/submissions/4520>
- **BurstGPT v1.1** (CC-BY-4.0) — real ChatGPT/GPT-4 inference trace.
  <https://github.com/HPMLL/BurstGPT>
- **IEEE 123-bus feeder** — shipped under `IEEETestCases/123Bus/`.

The **EoS adapter is trained and evaluated on grid / electrical-engineering Q&A prompts** (120 held-out
for evaluation), from **STEM-AI Electrical-Engineering**, **SimuGPT grid-connection-qa**, and
**BAAI IndustryCorpus2** (power/energy). See [`data/README.md`](data/README.md) — note the STEM-AI custom
`stem.ai.mtl` license caveat before redistribution.

Two external simulators are referenced (clone separately; not redistributed here):

- **FlexDC-Sim** (BSD-3) — <https://github.com/peaclab/flexdc-sim>
- **RAPS / ExaDigiT** (Apache-2.0 / MIT) — <https://code.ornl.gov/exadigit/raps>

Base LLMs: `Qwen/Qwen2.5-7B-Instruct` and `NousResearch/Meta-Llama-3-8B-Instruct` (Hugging Face Hub).

## Responsible use

This is **defensive security research**. It demonstrates that data-center flexibility counted as grid
reserve must be verified by behavioral, power-grounded auditing — not assumed. The repository trains
adapters against models you control and measures their power/grid impact in simulation. Do not deploy
these adapters into production model supply chains.

## License & citation

Code is released under the [MIT License](LICENSE). Third-party datasets and simulators carry their own
licenses (see above and `data/README.md`). If you use this work, please cite the accompanying paper
*(citation to be added on publication)* and the underlying datasets (NLR EULP, BurstGPT) and
simulators (FlexDC-Sim, RAPS/ExaDigiT).
