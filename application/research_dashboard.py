"""Read the frozen Stage 11 reports. No inference, fitting or test arrays."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

METRICS = {'average_precision':'Average precision (AP)', 'roc_auc':'ROC-AUC',
           'f1':'F1 score', 'mcc':'Matthews correlation', 'precision':'Precision',
           'recall':'Recall', 'balanced_accuracy':'Balanced accuracy', 'accuracy':'Accuracy',
           'brier_calibrated':'Calibrated Brier score (lower is better)',
           'brier_raw':'Raw Brier score (lower is better)'}
PRIMARY = 'joint_hybrid'
CONTROL = 'joint_cnn'
OPT = 'optimized_hybrid_blend'
OPS = ('max_f1','recall_target')
MODELS = {'dummy','logistic_regression','random_forest','hist_gradient_boosting','statistical_matched','hmm_only','statistical_plus_hmm','basic','mutation','frozen_cnn','frozen_hybrid','joint_cnn','joint_hybrid',OPT}
PLOTS = {'roc.png':'ROC curve','pr.png':'Precision–recall curve','calibration.png':'Calibration curve','model_comparison.png':'AP comparison','ablation_intervals.png':'Paired bootstrap intervals'}

def load_research(root):
    folder = Path(root)/'reports/stage11'
    protocol_bytes = (folder/'frozen_protocol.json').read_bytes()
    digest = hashlib.sha256(protocol_bytes).hexdigest()
    protocol = json.loads(protocol_bytes)
    report = (folder/'final_evaluation_report.txt').read_text(encoding='utf-8')
    if 'FINAL STATUS: PASS' not in report.splitlines() or f'Protocol SHA256: {digest}' not in report.splitlines():
        raise ValueError('Stage 11 final report or protocol checksum is not verified.')
    if set(protocol['model_order']) != MODELS or len(protocol['model_order']) != 14:
        raise ValueError('Unexpected Stage 11 model order.')
    df = pd.read_csv(folder/'all_test_metrics.csv')
    final = pd.read_csv(folder/'final_model_comparison.csv')
    ci = pd.read_csv(folder/'group_bootstrap_intervals.csv')
    required = {'model','operating_point','threshold','training_rows',*METRICS}
    if not required.issubset(df.columns) or not required.issubset(final.columns):
        raise ValueError('Missing Stage 11 metric columns.')
    if len(df)!=28 or set(zip(df.model,df.operating_point)) != {(n,o) for n in MODELS for o in OPS}:
        raise ValueError('Expected 14 models at both frozen operating points.')
    if len(final)!=14 or set(final.model)!=MODELS or set(final.operating_point)!={'max_f1'}:
        raise ValueError('Invalid maximum-F1 comparison report.')
    for frame in (df,final):
        if not np.isfinite(frame[list(METRICS)+['threshold']].to_numpy(dtype=float)).all():
            raise ValueError('Nonfinite Stage 11 metrics.')
    for row in df.itertuples():
        if not np.isclose(row.threshold,protocol['thresholds'][row.model][row.operating_point],atol=1e-12,rtol=0):
            raise ValueError('Report threshold disagrees with frozen protocol.')
    a = df[df.operating_point=='max_f1'].set_index('model').sort_index()
    b = final.set_index('model').sort_index()
    if not np.allclose(a[list(METRICS)+['threshold','training_rows']].to_numpy(float),b[list(METRICS)+['threshold','training_rows']].to_numpy(float),atol=1e-10,rtol=0):
        raise ValueError('Stage 11 CSV reports disagree.')
    if not {'estimand','estimate','ci_low','ci_high','replicates','groups'}.issubset(ci.columns):
        raise ValueError('Missing bootstrap interval columns.')
    gain = ci[ci.estimand=='primary_hmm_gain']
    if len(gain)!=1 or not np.isfinite(gain[['estimate','ci_low','ci_high']].to_numpy(float)).all():
        raise ValueError('Primary bootstrap interval missing or invalid.')
    g = gain.iloc[0]
    if g.ci_low>g.ci_high or not np.isclose(g.estimate,a.loc[PRIMARY,'average_precision']-a.loc[CONTROL,'average_precision'],atol=1e-9,rtol=0):
        raise ValueError('Primary AP difference disagrees with comparison table.')
    return {'metrics':df,'intervals':ci,'gain':g.to_dict(),'protocol':protocol,'sha256':digest,'report':report,'folder':folder}
