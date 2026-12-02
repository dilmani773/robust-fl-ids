# Research Plan: Robust Federated Intrusion Detection for 5G

Author: Hiyumi D. Suriyapperuma
Duration: 12 weeks (December 2026 to early March 2027)

## 1. Research question

**Main question (RQ1).**
In federated intrusion detection on 5G network flows, how well do Krum, coordinate-wise median and trimmed mean protect the global model against label flipping and model poisoning, compared with FedAvg?

**RQ2 (the key angle).**
How does non-IID client data change that protection?

Robust aggregators assume that honest clients send similar updates.
In intrusion detection this is often false.
One base station may see mostly DDoS traffic.
Another may see mostly port scans.
So honest clients can look like outliers, and a robust aggregator may reject them.
We measure this cost directly.

**RQ3 (stretch goal, weeks 9 to 10).**
When we add client-level differential privacy (DP-FedAvg style clipping and noise), how much accuracy do we lose, and does DP change robustness to poisoning?

**Why this is finishable in 3 months.**
* One dataset, one small model (MLP on tabular flow features).
* CPU is enough. Each run takes minutes, not hours.
* The attacks and aggregators are short, well defined functions.
* The novelty is a careful, honest measurement on a 5G dataset under non-IID data. Not a new algorithm.

## 2. Dataset

**Main: 5G-NIDD** (Samarakoon, Siriwardhana, Porambage, Liyanage et al.).
* Collected on a real 5G test network at the University of Oulu.
* Two base stations, each with benign users and an attacker node.
* Benign traffic plus DoS/DDoS and port scan attacks.
* Download: IEEE DataPort (DOI 10.21227/xtep-hv36) or the Fairdata mirror linked from the NetsLab page.
* Cite both the 2022 arXiv paper and the 2025 IEEE Data Descriptions paper.

**Why this dataset.** It is 5G traffic, and it comes from NetsLab, the lab you want to join.

**Optional second dataset (only if time allows):** UNSW-NB15 or CIC-IDS2017, to check that results generalise.

**Natural non-IID split.** 5G-NIDD has two base stations. A second experiment can treat each base station as a group of clients. This is a realistic non-IID setting and a nice point for the paper.

## 3. Experimental design

| Factor | Values |
|---|---|
| Aggregator | FedAvg, Krum, Median, Trimmed mean |
| Attack | None, label flipping, model poisoning (sign flip, scaled) |
| Malicious fraction | 0%, 10%, 20%, 30% |
| Data split | IID, Dirichlet alpha = 1.0, 0.5, 0.1 |
| Seeds | 5 per setting |
| Clients | 20 clients, all join every round (keep simple first) |
| Rounds | 50 (check convergence first) |

Do not run the full grid at once. Start with one row, check it, then grow.

## 4. Honest evaluation rules

1. **One global test set, made first.** Split 20% of the data as test before anything else. No client ever trains on it. It is only touched for final numbers.
2. **Validation set for tuning.** Tune learning rate, epochs and rounds on validation only. Freeze these before running the attack grid.
3. **Remove duplicates before splitting.** Flow datasets have many repeated rows. Duplicates across train and test inflate scores.
4. **Drop leaky columns.** Remove IP addresses, timestamps, row index, and any column that encodes the label (for example "Attack Tool").
5. **Fit preprocessing on training data only.** Scaler and encoders never see test data.
6. **Fixed seeds.** Seed Python, NumPy and PyTorch. Save the seed and config with every result.
7. **Fair baselines.**
   * Centralised model (upper bound).
   * FedAvg with no attack.
   * Every robust aggregator with no attack (to show its clean cost).
   * Same model, same hyperparameters, same rounds for every aggregator.
8. **Right metrics.** Accuracy is misleading because classes are imbalanced. Report macro F1, per class recall, attack detection rate and false alarm rate.
9. **Attack metric.** For targeted label flipping (attack labelled as benign), report the share of attack test samples predicted as benign.
10. **Mean and standard deviation over 5 seeds.** Never report a single lucky run.
11. **Report failures too.** If an aggregator breaks under non-IID data with no attack, that is a result.

## 5. Weekly plan

| Week | Dates (approx.) | Goal | Output |
|---|---|---|---|
| 1 | 1 to 7 Dec | Setup, read FedAvg paper, download 5G-NIDD, explore columns | Repo, EDA notebook, column list |
| 2 | 8 to 14 Dec | Clean data, splits, centralised MLP baseline | Centralised macro F1 with 5 seeds |
| 3 | 15 to 21 Dec | Own FL loop with FedAvg, IID and Dirichlet partitions | FedAvg curves, IID vs non-IID |
| 4 | 22 to 28 Dec | Flower version of the same FedAvg. Check it matches. Read Krum and median/trimmed mean papers | Flower app, matching numbers |
| 5 | 29 Dec to 4 Jan | Implement Krum, median, trimmed mean with unit tests | Clean runs for all 4 aggregators |
| 6 | 5 to 11 Jan | Label flipping attack (untargeted and targeted) | First attack results |
| 7 | 12 to 18 Jan | Model poisoning (sign flip, scaling). Read Fang et al. | Second attack results |
| 8 | 19 to 25 Jan | Full grid run, 5 seeds, results tables and plots | Main results (RQ1, RQ2) |
| 9 | 26 Jan to 1 Feb | Add DP: clipping plus Gaussian noise | Privacy vs accuracy curve |
| 10 | 2 to 8 Feb | DP combined with robust aggregation | RQ3 results |
| 11 | 9 to 15 Feb | Base station split experiment, ablations, clean up code | Final figures |
| 12 | 16 Feb to early Mar | Write README and 4 page workshop draft | Paper draft, tagged release |

Buffer: weeks 11 and 12 can absorb one week of delay. If time is short, drop RQ3 first. RQ1 and RQ2 alone make a complete project.

## 6. Papers to read first (in this order)

1. McMahan et al., 2017. *Communication-Efficient Learning of Deep Networks from Decentralized Data.* AISTATS. (FedAvg)
2. Blanchard et al., 2017. *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent.* NeurIPS. (Krum)
3. Yin et al., 2018. *Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates.* ICML. (Median, trimmed mean)
4. Fang et al., 2020. *Local Model Poisoning Attacks to Byzantine-Robust Federated Learning.* USENIX Security. (Shows robust aggregators can still be broken)
5. Tolpegin et al., 2020. *Data Poisoning Attacks Against Federated Learning Systems.* ESORICS. (Label flipping in FL)

Read later:
* McMahan et al., 2018. *Learning Differentially Private Recurrent Language Models.* ICLR. (DP-FedAvg, for RQ3)
* Samarakoon et al., 2022 / Siriwardhana et al., 2025. 5G-NIDD papers. (Dataset)
* Recent NetsLab papers on federated learning for 5G/6G security, to see how your work fits their direction.

## 7. Threats to validity (write these in the paper)

* Simulation, not a real 5G deployment.
* One main dataset.
* Simple attacks. Adaptive attacks (Fang et al.) are stronger.
* The scaler is fit on pooled training data. In a real system clients would need to share feature statistics in a private way.
