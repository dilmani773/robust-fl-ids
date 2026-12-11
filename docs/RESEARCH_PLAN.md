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

**RQ3 (added Dec 2026, weeks 9 to 10).**
Can a method keep rare attack classes under non-IID data and still resist poisoning?
We test known label-skew methods (FedRS, FedLC) on their own, under attack, and combined with median aggregation (Section 8).

**RQ4 (stretch goal).**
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
| 1 | 1 to 7 Dec | Setup, read FedAvg paper, download 5G-NIDD, explore columns | Done |
| 2 | 8 to 14 Dec | Clean data, splits, centralised baseline, FedAvg (IID, alpha 0.5, alpha 0.1), Krum, median, trimmed mean, unweighted mean control, attack code | Done ahead of plan |
| 3 | 15 to 21 Dec | First attack scan: alpha 0.5, 20% malicious, 4 attacks x 5 aggregators, 2 seeds | First attack results |
| 4 | 22 to 28 Dec | Flower version of the same FedAvg. Check it matches | Flower app, matching numbers |
| 5 to 6 | 29 Dec to 11 Jan | Attacks at alpha 0.1 and IID, 10% and 30% malicious, 5 seeds for the main settings | Main results (RQ1, RQ2) |
| 7 to 8 | 12 to 25 Jan | FedRS and FedLC: implement, tune on validation, run without attack | RQ3 baselines |
| 9 to 10 | 26 Jan to 8 Feb | FedRS/FedLC under attack, and combined with median | RQ3 results |
| 11 | 9 to 15 Feb | TTL ablation, base station split, clean up code. DP only if time allows | Final figures |
| 12 to 13 | 16 Feb to early Mar | Write workshop paper (SECURENET style), README, tagged release | Paper draft |

Buffer: week 11 can absorb one week of delay. If time is short, drop DP (RQ4) first, then the base station split. RQ1 to RQ3 make a complete paper.

## 6. Results so far (alpha 0.1 unless stated, 5 seeds)

| Setting | Rounds | Macro F1 | False alarms |
|---|---|---|---|
| Centralised | n/a | 0.970 +/- 0.003 | 0.1% |
| FedAvg, IID | 50 | 0.961 +/- 0.002 | 0.3% |
| FedAvg, alpha 0.5 | 50 | 0.956 +/- 0.011 | 0.3% |
| FedAvg, alpha 0.1 | 100 | 0.780 +/- 0.158 | 4.6% |
| Unweighted mean, alpha 0.1 | 100 | 0.882 +/- 0.116 | 2.3% |
| Median, alpha 0.1 | 100 | 0.899 +/- 0.064 | 3.0% |
| Trimmed mean, alpha 0.1 | 100 | 0.849 +/- 0.111 | 1.9% |
| Krum, alpha 0.1 | 100 | 0.542 +/- 0.106 | 21.2% |

What we learned:
* Strong non-IID data (alpha 0.1) is what hurts FedAvg. Alpha 0.5 is almost as good as IID.
* Most of the gain of median over FedAvg comes from equal client weighting (the unweighted mean control), not from robustness.
* Krum fails under non-IID data even with no attack.
* PortScan (354 rows) stays hard for every method.
* At 100 rounds the best round was 84 to 97, so models were still improving. A 200-round check (2 seeds) tests whether the ranking holds.

## 7. Methods for rare classes (RQ3)

Both methods change only the local loss. Neither paper considers poisoning attacks, which is our new angle.

**FedRS** (Li and Zhan, KDD 2021). Restricted softmax: during local training, the scores of classes a client does not have are multiplied by a factor between 0 and 1. A factor of 1 is plain FedAvg.
* Values in the paper: 0.0, 0.1, 0.5, 0.9, 1.0. They found 0.5 near best in most settings, sometimes 0.9.
* Their gains were largest when only 10% of clients join each round. With all clients every round (our setup), the gain was small. Expect a small effect.
* Our plan: test 0.1, 0.5, 0.9.
* Section 4.4 of the paper also describes class-wise ("fine-grained") aggregation of the output layer. This is not new, so we do not claim it.

**FedLC** (Zhang et al., ICML 2022). Logit calibration: adds a margin to each class score in the local loss, larger for classes with fewer local samples. Margin uses tau times n to the power of -1/4, where n is the local count of that class.
* The paper does not report the tau it used. We tune tau on the validation set: 0.1, 0.5, 1.0, 2.0.
* A class with n = 0 gives an infinite margin. We use n = max(n, 1) and state this in the paper.
* Their setup is close to ours: 20 clients, Dirichlet split with 0.05 to 0.5, 5 seeds. Their Dirichlet parameter is called beta; ours is alpha.

**Naming note.** In our paper, alpha means the Dirichlet parameter. Use a different symbol for the FedRS factor.

**Open question for RQ3.** Class-wise methods give rare classes more say. If one of the few clients with a rare class is malicious, does it now control that class? We test targeted attacks on rare classes.

## 8. Papers to read first (in this order)

1. McMahan et al., 2017. *Communication-Efficient Learning of Deep Networks from Decentralized Data.* AISTATS. (FedAvg)
2. Blanchard et al., 2017. *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent.* NeurIPS. (Krum)
3. Yin et al., 2018. *Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates.* ICML. (Median, trimmed mean)
4. Fang et al., 2020. *Local Model Poisoning Attacks to Byzantine-Robust Federated Learning.* USENIX Security. (Shows robust aggregators can still be broken)
5. Tolpegin et al., 2020. *Data Poisoning Attacks Against Federated Learning Systems.* ESORICS. (Label flipping in FL)

Read later:
* Li and Zhan, 2021. *FedRS: Federated Learning with Restricted Softmax for Label Distribution Non-IID Data.* KDD. https://doi.org/10.1145/3447548.3467254
* Zhang et al., 2022. *Federated Learning with Label Distribution Skew via Logits Calibration.* ICML. https://arxiv.org/abs/2209.00189
* Karimireddy, He and Jaggi, 2022. *Byzantine-Robust Learning on Heterogeneous Datasets via Bucketing.* ICLR. https://arxiv.org/abs/2006.09365 (Read next. Shows that robust aggregators fail on non-IID data even with no attack, and fixes this by averaging random groups of clients before the robust rule. This is the closest prior work to our Krum and median results.)
* McMahan et al., 2018. *Learning Differentially Private Recurrent Language Models.* ICLR. (DP-FedAvg, for RQ4)
* Samarakoon et al., 2022 / Siriwardhana et al., 2025. 5G-NIDD papers. (Dataset)
* Recent NetsLab papers on federated learning for 5G/6G security, to see how your work fits their direction.

**How our work differs from the bucketing paper.** They already show that robust rules break under non-IID data. We must cite them and not claim this as new. Our new points are:
* Real 5G intrusion data with very rare attack classes, not image benchmarks.
* The unweighted mean control. It shows how much of median's gain comes only from equal client weighting.
* Per class results, so we see which attack types a rule loses (for example PortScan).
* Later: rare class methods (FedRS, FedLC) under attack (RQ3).

Possible extra experiment: add bucketing as one more aggregator (bucket size 2), since it is only a few lines of code.

## 9. Threats to validity (write these in the paper)

* Simulation, not a real 5G deployment.
* One main dataset.
* Simple attacks. Adaptive attacks (Fang et al.) are stronger.
* The scaler is fit on pooled training data. In a real system clients would need to share feature statistics in a private way.