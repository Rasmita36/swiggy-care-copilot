# Swiggy Care Copilot

## Overview
Swiggy Care Copilot is an end-to-end Python system that predicts food-delivery refund risk, triages customer support tickets, retrieves grounded care policies via RAG, orchestrates tools with conversation memory, and serves predictions through a local FastAPI service.

## Setup
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
## Part A establishes the repository, generates synthetic data, audits
## and cleans orders, and creates reusable features.

## How to reproduce

Run these commands from the repository root in this order:

```powershell
python src/generate_data.py
python src/features.py
```
## Repository layout

```text
swiggy-care-copilot/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── models/
├── notebooks/
├── prompts/
├── src/
│   ├── __init__.py
│   ├── generate_data.py
│   ├── data.py
│   └── features.py
├── requirements.txt
└── README.md
```

## Versions used

Python: record the output of `python --version`.
Dependencies are pinned in requirements.txt.
Record the installed package versions using:
```powershell
python -m pip freeze
```
