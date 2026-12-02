# Robust Federated Intrusion Detection for 5G

How well do robust aggregation rules protect federated intrusion detection on 5G traffic from poisoning attacks, and how does non-IID data change that?

This repo studies:
* FedAvg vs Krum, coordinate-wise median and trimmed mean.
* Label flipping and model poisoning from malicious clients.
* IID vs non-IID (Dirichlet) client data.
* Later: differential privacy and the privacy vs accuracy trade-off.

Dataset: [5G-NIDD](https://netslab.ucd.ie/5g-nidd/), collected on a real 5G test network.

See [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) for the research questions, weekly plan and evaluation rules.

## Status

- [x] Week 1 to 2: data pipeline and centralised baseline
- [ ] Week 3: own FL loop with FedAvg
- [ ] Week 4: Flower version
- [ ] Week 5: robust aggregators
- [ ] Week 6 to 7: attacks
- [ ] Week 8: full results
- [ ] Week 9 to 10: differential privacy

## Setup (Windows)

```powershell
git clone https://github.com/<your-username>/robust-fl-ids.git
cd robust-fl-ids
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Quick test with fake data

```powershell
python scripts/make_synthetic_data.py
python scripts/prepare_data.py --config configs/synthetic.yaml
python scripts/run_centralised.py --config configs/synthetic.yaml --seeds 0 1
pytest -q
```

## Real data

1. Download 5G-NIDD from IEEE DataPort and put the CSV in `data/raw/5G-NIDD/`.
2. Check the file name and column names. Update `configs/default.yaml`.
3. Run:

```powershell
python scripts/prepare_data.py --config configs/default.yaml
python scripts/run_centralised.py --config configs/default.yaml
```

## Repo layout

```
configs/         experiment settings (YAML)
data/            raw and processed data (not in git)
docs/            research plan and notes
results/         final tables and figures
scripts/         entry points you run
src/flids/       library code (data, model, training)
tests/           unit tests
```

## Evaluation rules

* Test set is split first and only used for final numbers.
* Duplicates and leaky columns are removed before splitting.
* Preprocessing is fit on training data only.
* Every result is the mean and standard deviation over 5 seeds.
* Macro F1, per class recall, detection rate and false alarm rate. Not only accuracy.

## Citation

If you use 5G-NIDD, cite:

> S. Samarakoon, Y. Siriwardhana, P. Porambage, M. Liyanage, S.-Y. Chang, J. Kim, J. Kim, M. Ylianttila. 5G-NIDD: A Comprehensive Network Intrusion Detection Dataset Generated over 5G Wireless Network. arXiv:2212.01298, 2022.

## Author

Hiyumi D. Suriyapperuma, University of Peradeniya
