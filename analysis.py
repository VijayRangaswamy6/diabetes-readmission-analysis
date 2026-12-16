"""Compare classifiers on held-out patients. Only aggregate results leave memory."""
from pathlib import Path
import sys
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix

FEATURES = ['time_in_hospital', 'num_lab_procedures', 'num_procedures',
            'num_medications', 'number_outpatient', 'number_emergency',
            'number_inpatient', 'number_diagnoses']


def evaluate(path):
    data = pd.read_csv(path, usecols=FEATURES + ['patient_nbr', 'readmitted'])
    assert data.readmitted.isin(['<30', '>30', 'NO']).all()
    assert not data.isna().any().any()
    x, y, groups = data[FEATURES], data.readmitted.eq('<30'), data.patient_nbr
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    train, test = next(split.split(x, y, groups))
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    print(len(data), groups.nunique(), len(test), groups.iloc[test].nunique())
    models = {
        'Logistic regression': make_pipeline(StandardScaler(), LogisticRegression()),
        'Decision tree': DecisionTreeClassifier(max_depth=5, min_samples_leaf=60, random_state=42),
        'Random forest': RandomForestClassifier(n_estimators=100, min_samples_leaf=50,
                                                 random_state=42, n_jobs=2)
    }
    truth = y.iloc[test]
    rows = []
    for name, model in models.items():
        model.fit(x.iloc[train], y.iloc[train])
        prob = model.predict_proba(x.iloc[test])[:, 1]
        ap = average_precision_score(truth, prob)
        auc = roc_auc_score(truth, prob)
        for step in range(1, 11):
            cutoff = step / 20
            tn, fp, fn, tp = confusion_matrix(truth, prob >= cutoff, labels=[False, True]).ravel()
            assert tn + fp + fn + tp == len(test)
            rows.append(dict(model=name, cutoff=cutoff, average_precision=ap, roc_auc=auc,
                             prevalence=truth.mean(), tp=tp, fp=fp, fn=fn, tn=tn,
                             precision=tp / (tp + fp) if tp + fp else None,
                             recall=tp / (tp + fn)))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    result = evaluate(sys.argv[1])
    result.to_csv(Path(__file__).with_name('results.csv'), index=False, float_format='%.6f')
    print(result[result.cutoff == .15].to_string(index=False))
