# Datasets

This study uses **only public, real-world data**. The repository ships the small
*processed* daily load shapes under [`real_profiles/`](real_profiles/) (per-unit, mean = 1.0),
so every grid/controller figure regenerates out of the box. To rebuild those shapes from
scratch, download the raw sources below into `data/real_profiles/raw/` and run the prep scripts.

| Source | What it provides | License | Download |
|---|---|---|---|
| **NLR End-Use Load Profiles (EULP)** — National Laboratory of the Rockies (formerly NREL); ResStock + ComStock, `amy2018_release_2`, state = CA, `upgrade=0` | Real residential & commercial background feeder load shapes | Public domain (U.S. Gov.) / CC0-like | https://data.openei.org/submissions/4520 · https://www.nrel.gov/buildings/end-use-load-profiles |
| **BurstGPT v1.1** (HPMLL) — ~1.43M real ChatGPT/GPT-4 requests over ~61 days | Real diurnal LLM-inference demand shape (data-center critical load) | CC-BY-4.0 | https://github.com/HPMLL/BurstGPT |
| **IEEE 123-bus test feeder** (shipped in [`../IEEETestCases/123Bus/`](../IEEETestCases/123Bus/)) | Distribution network for the OpenDSS grid solve | Public (IEEE PES test case) | https://cmte.ieee.org/pes-testfeeders/resources/ |

The base LLMs are **not** redistributed here; pull them from the Hugging Face Hub:

| Model | Hub id |
|---|---|
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` |
| Llama-3-8B-Instruct | `NousResearch/Meta-Llama-3-8B-Instruct` |

## Rebuilding the processed shapes

```bash
# 1. Residential + commercial background load (NLR EULP)
#    Place resstock / comstock CA aggregate CSVs in data/real_profiles/raw/ as
#    residential_sfd_ca.csv and commercial_mediumoffice_ca.csv, then:
python -I flexdc_attack/prep_real_profiles.py

# 2. Data-center inference shape (BurstGPT)
#    Place the BurstGPT trace in data/real_profiles/raw/burstgpt.csv, then:
python -I flexdc_attack/prep_dc_profile.py
```

> **Security note.** Downloaded files are untrusted. Keep them only under
> `data/real_profiles/raw/`, and run the prep scripts with `python -I` (isolated mode)
> exactly as shown — they read the raw CSVs by path and never import from that directory.

## What is shipped vs. downloaded

- **Shipped** (small, in-repo): processed per-unit daily shapes (`real_profiles/*.csv`, `*.txt`,
  `profiles_meta.json`) and the IEEE 123-bus feeder.
- **Download separately**: the raw NLR/BurstGPT CSVs, the base LLM weights, and the two external
  simulators (see the top-level `README.md`).
