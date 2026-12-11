# Robust Federated Intrusion Detection for 5G

How well do robust aggregation rules protect federated intrusion detection on 5G traffic from poisoning attacks, and how does non-IID data change that?

This repo studies:
* FedAvg vs Krum, coordinate-wise median and trimmed mean.
* Label flipping and model poisoning from malicious clients.
* IID vs non-IID (Dirichlet) client data.
* Later: differential privacy and the privacy vs accuracy trade-off.

Dataset: [5G-NIDD](https://netslab.ucd.ie/5g-nidd/), collected on a real 5G test network at the University of Oulu.

See [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) for the research questions, weekly plan and evaluation rules, and [docs/DATA_NOTES.md](docs/DATA_NOTES.md) for every data cleaning step.

## Status

- [x] Data pipeline and centralised baseline
- [x] Own FL simulation with FedAvg, IID and Dirichlet client splits
- [x] Robust aggregators: Krum, median, trimmed mean
- [ ] Flower version of the same setup
- [x] Attack code: label flipping, targeted flipping, sign flipping, scaling
- [ ] Attack experiments over all aggregators
- [ ] Rare class methods (FedRS, FedLC) under attack
- [ ] Differential privacy

## Data cleaning findings

5G-NIDD `Combined.csv` has 1,215,890 flows. Before any training:
* **69% of rows are exact duplicates** (837,085 removed). Without this step, the same row can be in both train and test.
* **67,479 rows have the same features but different labels**, almost all Benign vs UDPFlood. They are removed, so a clean baseline is not hidden by label noise.
* The three port scan classes are merged into `PortScan`, because the file has no port numbers and the scans look the same.
* Columns that leak the label or may identify a host (TTL, hops, TCP base numbers, VLAN IDs) are dropped.

After cleaning: 311,326 rows, 7 classes. Full details in [docs/DATA_NOTES.md](docs/DATA_NOTES.md).

## Early results

No attacks yet. Test macro F1, mean and standard deviation over 5 seeds. 20 clients, all join every round.

| Setting | Rounds | Macro F1 | False alarms |
|---|---|---|---|
| Centralised | n/a | 0.970 +/- 0.003 | 0.1% |
| FedAvg, IID | 50 | 0.961 +/- 0.002 | 0.3% |
| FedAvg, Dirichlet alpha 0.5 | 50 | 0.956 +/- 0.011 | 0.3% |
| FedAvg, alpha 0.1 | 100 | 0.780 +/- 0.158 | 4.6% |
| Unweighted mean, alpha 0.1 | 100 | 0.882 +/- 0.116 | 2.3% |
| Median, alpha 0.1 | 100 | 0.899 +/- 0.064 | 3.0% |
| Trimmed mean, alpha 0.1 | 100 | 0.849 +/- 0.111 | 1.9% |
| Krum, alpha 0.1 | 100 | 0.542 +/- 0.106 | 21.2% |
| FedAvg, alpha 0.1 (2 seeds) | 200 | 0.727 +/- 0.173 | 1.0% |
| Unweighted mean, alpha 0.1 (2 seeds) | 200 | 0.903 +/- 0.075 | 0.8% |
| Median, alpha 0.1 (2 seeds) | 200 | 0.899 +/- 0.074 | 1.6% |

What this shows so far:
* Mild non-IID data (alpha 0.5) costs almost nothing. Strong non-IID data (alpha 0.1) hurts FedAvg a lot.
* Most of median's gain over FedAvg comes from giving every client equal weight, not from robustness. The unweighted mean control shows this.
* Krum fails on strongly non-IID data even with no attack. This agrees with Karimireddy et al. (ICLR 2022).
* PortScan, the rarest class, stays hard for every method.

The 200-round check (2 seeds) gives the same ranking. FedAvg does not catch up with more rounds, so its problem is weighting, not too few rounds.

## Setup (Windows)

```powershell
git clone https://github.com/dilmani773/robust-fl-ids.git
cd robust-fl-ids
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest -q
```

## Quick test with fake data

```powershell
python scripts/make_synthetic_data.py
python scripts/prepare_data.py --config configs/synthetic.yaml
python scripts/run_centralised.py --config configs/synthetic.yaml --seeds 0 1
python scripts/run_federated.py --config configs/synthetic.yaml --partition iid --seeds 0
```

## Real data

1. Download `Combined.zip` from the [Fairdata mirror of 5G-NIDD](https://etsin.fairdata.fi/dataset/9d13ef28-2ca7-44b0-9950-225359afac65) (open access, CC BY 4.0).
2. Extract it to `data/raw/5G-NIDD/combined/Combined.csv`.
3. Run:

```powershell
# Clean, split and preprocess once
python scripts/prepare_data.py --config configs/default.yaml

# Centralised baseline (upper bound)
python scripts/run_centralised.py --config configs/default.yaml --seeds 0 1 2 3 4

# Federated: choose a partition and an aggregator
python scripts/run_federated.py --config configs/default.yaml --partition iid --seeds 0 1 2 3 4
python scripts/run_federated.py --config configs/default.yaml --partition dirichlet --alpha 0.1 --aggregator krum --seeds 0 1 2 3 4

# One table of all finished runs
python scripts/summarize_results.py
```

Aggregators: `fedavg`, `krum`, `median`, `trimmed_mean`. Settings such as the number of clients, rounds, Krum's `f` and the trim ratio are in `configs/default.yaml`.

## Repo layout

```
configs/         experiment settings (YAML)
data/            raw and processed data (not in git)
docs/            research plan and data notes
results/         summary table (single runs are not in git)
scripts/         entry points you run
src/flids/       library code (data, model, training, federated)
tests/           unit tests
```

## Evaluation rules

* Test set is split first and only used for final numbers.
* Duplicates and leaky columns are removed before splitting.
* Preprocessing is fit on training data only.
* Model selection uses a validation set held by the server.
* Every result is the mean and standard deviation over 5 seeds.
* Macro F1, per class recall, detection rate and false alarm rate. Not only accuracy.

## Dataset citation

> Y. Siriwardhana, S. Samarakoon, P. Porambage, M. Liyanage, S.-Y. Chang, J. Kim, J. Kim, M. Ylianttila. Descriptor: 5G Wireless Network Intrusion Detection Dataset (5G-NIDD). IEEE Data Descriptions, 2025. doi:10.1109/IEEEDATA.2025.3592888

> S. Samarakoon, Y. Siriwardhana, P. Porambage, M. Liyanage, S.-Y. Chang, J. Kim, J. Kim, M. Ylianttila. 5G-NIDD: A Comprehensive Network Intrusion Detection Dataset Generated over 5G Wireless Network. arXiv:2212.01298, 2022.

## Author

Hiyumi D. Suriyapperuma, University of Peradeniya