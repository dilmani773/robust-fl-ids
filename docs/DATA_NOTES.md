# Data Notes: 5G-NIDD Combined.csv

File: `Combined.csv` from the Fairdata mirror of 5G-NIDD (CC BY 4.0).
Label column: `Attack Type`.

## Raw data

* 1,215,890 rows, 52 columns.
* 9 classes: Benign and 8 attacks.

## Cleaning steps (in order)

1. **Dropped leaky columns.**
   `Label`, `Attack Tool` (copies of the label), `Unnamed: 0`, `Seq`, `Offset` (row order and capture position).
2. **Dropped possible host fingerprints.**
   `sTtl`, `dTtl`, `sHops`, `dHops`, `SrcTCPBase`, `DstTCPBase`, `sVid`, `dVid`.
   These may let a model learn "this is the attacker machine" instead of "this is an attack".
   To test later with an ablation.
3. **Merged the three scan classes into `PortScan`.**
   `Combined.csv` has no port numbers. Without ports, SYN, TCP Connect and UDP scans give identical flow records.
4. **Removed exact duplicate rows.** 837,085 rows removed (69% of the data).
5. **Removed rows with the same features but different labels.** 67,479 rows removed.
   Almost all are Benign (33,714) vs UDPFlood (33,708).
   With these features, many benign UDP flows look exactly like UDP flood flows.

## After cleaning

311,326 rows, 7 classes, 74 features after encoding.

| Class | Rows |
|---|---|
| HTTPFlood | 136,143 |
| SlowrateDoS | 72,933 |
| Benign | 50,451 |
| UDPFlood | 42,471 |
| SYNFlood | 8,368 |
| ICMPFlood | 606 |
| PortScan | 354 |

Split (stratified, seed 42): train 217,927, validation 31,133, test 62,266.

## Why this matters

* Without step 4, the same row can be in both train and test. Scores look better than they are.
* Step 5 removes label noise. This gives a clean baseline, so changes in results come from the poisoning attacks we add, not from noise already in the data.
* Step 5 also removes some of the hardest Benign and UDPFlood flows. So results here are for "learnable" flows. We will also report a run with `drop_conflicting: false` as a check.

## Open questions

* Does keeping TTL and hop columns raise the score a lot? (ablation)
* Can `BTS1_BTS2_fields_preserved.csv` give the base station of each flow? (week 11)
