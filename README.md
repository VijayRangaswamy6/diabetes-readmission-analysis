# How many readmissions does a lower cutoff catch?

**Vijay Rangaswamy · Python · scikit-learn · 101,766 hospital encounters**

Lowering the random forest cutoff from 0.15 to 0.10 caught **752 additional readmissions** but produced **6,014 additional false positives** in the same held-out sample. The model has limited discrimination. This project looks at what that means when the number of flagged encounters matters.

Download [dashboard.html](dashboard.html) and open it locally. Switch models and move the cutoff to compare missed cases, precision and recall. The page contains aggregate counts only and runs offline.

| Random forest cutoff | Flagged | True positives | False positives | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| 0.10 | 10,184 | 1,420 | 8,764 | 13.9% | 66.0% |
| 0.15 | 3,418 | 668 | 2,750 | 19.5% | 31.1% |

## Evaluation

The target is the dataset's `<30` label. All other recorded outcomes form the negative class. Eight numeric hospital-use features describe each encounter. Patient identifiers only determine the split. All visits from any given patient stay together, so a repeat visitor cannot appear in both training and evaluation.

The test set contains 20,153 encounters from 14,304 of the 71,518 patients. With only 2,151 positive encounters, predicting the majority class would give 89.3% accuracy and zero recall.

| Model | Average precision | ROC AUC |
|---|---:|---:|
| Constant score | 0.107 | 0.500 |
| Logistic regression | 0.180 | 0.629 |
| Decision tree | 0.167 | 0.623 |
| Random forest | 0.182 | 0.630 |

The forest and logistic regression are close on one split. This comparison does not establish which generalises better. Cutoffs illustrate trade-offs on held-out data. They were not validated for deployment. These historical records include all discharge dispositions and give no guarantee of complete follow-up. This is an educational analysis with no clinical use.

## Reproduce

1. Download and extract [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) from UCI. Keep the raw CSV outside the repository.
2. Using Python 3.13 in a fresh virtual environment, run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python analysis.py /path/to/diabetic_data.csv
```

[analysis.py](analysis.py) checks the group split and confusion totals, then writes [results.csv](results.csv). The offline explorer is a snapshot of this run.

Data credit — Strack et al., UCI Machine Learning Repository, [doi:10.24432/C5230J](https://doi.org/10.24432/C5230J), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived model summaries only.
