#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from docx import Document
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE = Path('/Users/weizhimi/Desktop/SpatialDM-main/tutorial/simulation')
CKPT = BASE / 'exploratory data' / 'checkpoints'
OUT_DIR = BASE / 'exploratory data' / 'followup_13feature_analysis_20260416'

MODULES = {
    'Immune/interface': ['CD99_A', 'BAG6_A', 'LTA_A'],
    'Vascular/secreted': ['APLN_A', 'ADM_A', 'PROS1_A', 'KNG1_A'],
    'Neuroendocrine/signalling': ['CALCA_A', 'NRG3_A', 'ENHO_A'],
    'ECM/adhesion': ['LAMA5_A', 'CHAD_A', 'NCAM1_A'],
}

LABEL_MAP = {0: 'P1 / non-responder', 1: 'P7 / responder'}
COND_COLORS = {0: '#4C72B0', 1: '#DD8452'}


def setup() -> None:
    os.environ.setdefault('MPLCONFIGDIR', str(OUT_DIR / '.mplconfig'))
    (OUT_DIR / '.mplconfig').mkdir(parents=True, exist_ok=True)
    plt.style.use('default')
    plt.rcParams.update({
        'font.size': 11,
        'axes.titlesize': 15,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    sns.set_style('whitegrid')


def load_data() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    X = pd.read_pickle(CKPT / 'X_features.pkl')
    y = pd.read_pickle(CKPT / 'y_labels.pkl')
    features = list(pd.read_pickle(CKPT / 'features_13.pkl'))
    return X[features].copy(), pd.Series(y).astype(int).copy(), features


def fit_cv_model(X: pd.DataFrame, y: pd.Series, random_state: int) -> tuple[np.ndarray, float]:
    inner_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=random_state)
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegressionCV(
            Cs=[0.003, 0.01, 0.03, 0.1, 0.3, 1, 3],
            cv=inner_cv,
            penalty='elasticnet',
            solver='saga',
            l1_ratios=[0.7],
            scoring='average_precision',
            max_iter=5000,
            random_state=random_state,
            refit=True,
            n_jobs=None,
        )),
    ])
    model.fit(X, y)
    clf = model.named_steps['clf']
    coef = clf.coef_[0].copy()
    c_val = float(np.ravel(clf.C_)[0])
    return coef, c_val


def run_stability_selection(X: pd.DataFrame, y: pd.Series, features: list[str]) -> pd.DataFrame:
    splitter = StratifiedShuffleSplit(n_splits=40, test_size=0.2, random_state=42)
    records = []
    for split_idx, (train_idx, _) in enumerate(splitter.split(X, y), start=1):
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]
        coef, c_val = fit_cv_model(X_train, y_train, random_state=100 + split_idx)
        for feat, val in zip(features, coef):
            records.append({
                'split': split_idx,
                'feature': feat,
                'coef': float(val),
                'selected': bool(abs(val) > 1e-9),
                'sign': int(np.sign(val)),
                'C_selected': c_val,
            })
    coef_df = pd.DataFrame(records)
    grouped = coef_df.groupby('feature')
    summary = pd.DataFrame({
        'selection_frequency': grouped['selected'].mean(),
        'mean_coef': grouped['coef'].mean(),
        'median_coef': grouped['coef'].median(),
        'mean_abs_coef': grouped['coef'].apply(lambda s: np.mean(np.abs(s))),
        'sd_coef': grouped['coef'].std(ddof=0),
        'positive_selected_frequency': grouped.apply(lambda g: ((g['coef'] > 0) & g['selected']).sum() / max(g['selected'].sum(), 1)),
        'negative_selected_frequency': grouped.apply(lambda g: ((g['coef'] < 0) & g['selected']).sum() / max(g['selected'].sum(), 1)),
    }).reset_index()
    summary['sign_consistency'] = np.maximum(summary['positive_selected_frequency'], summary['negative_selected_frequency'])
    summary['direction'] = np.where(summary['median_coef'] >= 0, 'higher in P7', 'higher in P1')
    summary = summary.sort_values(['selection_frequency', 'mean_abs_coef'], ascending=[False, False]).reset_index(drop=True)
    coef_df.to_csv(OUT_DIR / 'stability_selection_coefficients_long.csv', index=False)
    summary.to_csv(OUT_DIR / 'stability_selection_summary.csv', index=False)
    return summary


def plot_stability(summary: pd.DataFrame) -> None:
    df = summary.sort_values('selection_frequency', ascending=True).copy()
    colors = np.where(df['median_coef'] >= 0, COND_COLORS[1], COND_COLORS[0])
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    ax.barh(df['feature'], df['selection_frequency'], color=colors, alpha=0.9)
    ax.scatter(df['mean_abs_coef'], np.arange(len(df)), color='black', s=28, zorder=3, label='mean |coefficient|')
    ax.set_xlabel('selection frequency across 40 resampled fits')
    ax.set_ylabel('feature')
    ax.set_title('Stability of the 13-feature panel under elastic-net resampling')
    ax.set_xlim(0, 1.05)
    ax.axvline(0.8, linestyle='--', color='gray', linewidth=1)
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color=COND_COLORS[1], lw=8, label='positive coefficient / higher in P7'),
        Line2D([0], [0], color=COND_COLORS[0], lw=8, label='negative coefficient / higher in P1'),
        Line2D([0], [0], marker='o', color='black', linestyle='None', label='mean |coefficient|'),
    ]
    ax.legend(handles=legend_handles, loc='lower right', frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'analysis1_stability_selection.png', bbox_inches='tight')
    fig.savefig(OUT_DIR / 'analysis1_stability_selection.pdf', bbox_inches='tight')
    plt.close(fig)


def evaluate_subset_cv(X: pd.DataFrame, y: pd.Series, selected_features: list[str]) -> dict[str, float]:
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    metrics = {'auroc': [], 'auprc': [], 'balanced_accuracy': []}
    for train_idx, test_idx in cv.split(X[selected_features], y):
        X_train = X.iloc[train_idx][selected_features]
        X_test = X.iloc[test_idx][selected_features]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=5000, class_weight='balanced', solver='lbfgs')),
        ])
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = pipe.predict(X_test)
        metrics['auroc'].append(roc_auc_score(y_test, y_prob))
        metrics['auprc'].append(average_precision_score(y_test, y_prob))
        metrics['balanced_accuracy'].append(balanced_accuracy_score(y_test, y_pred))
    return {
        'mean_auroc': float(np.mean(metrics['auroc'])),
        'sd_auroc': float(np.std(metrics['auroc'], ddof=0)),
        'mean_auprc': float(np.mean(metrics['auprc'])),
        'sd_auprc': float(np.std(metrics['auprc'], ddof=0)),
        'mean_balanced_accuracy': float(np.mean(metrics['balanced_accuracy'])),
        'sd_balanced_accuracy': float(np.std(metrics['balanced_accuracy'], ddof=0)),
    }


def run_topk_analysis(X: pd.DataFrame, y: pd.Series, stability_summary: pd.DataFrame) -> pd.DataFrame:
    ranking = stability_summary.sort_values(['selection_frequency', 'mean_abs_coef'], ascending=[False, False])['feature'].tolist()
    rows = []
    for k in range(1, len(ranking) + 1):
        feats = ranking[:k]
        stats = evaluate_subset_cv(X, y, feats)
        stats['k'] = k
        stats['features'] = ', '.join(feats)
        rows.append(stats)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / 'topk_incremental_performance.csv', index=False)
    return df


def plot_topk(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), sharex=True)
    metric_specs = [
        ('mean_auroc', 'sd_auroc', 'AUROC', '#4C72B0'),
        ('mean_auprc', 'sd_auprc', 'AUPRC', '#55A868'),
        ('mean_balanced_accuracy', 'sd_balanced_accuracy', 'Balanced accuracy', '#C44E52'),
    ]
    for ax, (mcol, scol, title, color) in zip(axes, metric_specs):
        x = df['k'].to_numpy()
        yv = df[mcol].to_numpy()
        sd = df[scol].to_numpy()
        ax.plot(x, yv, color=color, linewidth=2.2)
        ax.fill_between(x, yv - sd, yv + sd, color=color, alpha=0.18)
        ax.scatter(x, yv, color=color, s=24)
        ax.set_title(title)
        ax.set_xlabel('number of top-ranked features included')
        ax.set_ylabel('cross-validated performance')
        ax.set_xticks(range(1, len(df) + 1, 2))
        best_idx = int(np.argmax(yv))
        ax.annotate(f'best={yv[best_idx]:.3f}', (x[best_idx], yv[best_idx]), xytext=(6, 8), textcoords='offset points', fontsize=8)
    fig.suptitle('Incremental performance as features are added in stability-ranked order', y=1.02, fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'analysis2_topk_incremental_performance.png', bbox_inches='tight')
    fig.savefig(OUT_DIR / 'analysis2_topk_incremental_performance.pdf', bbox_inches='tight')
    plt.close(fig)


def plot_correlation_structure(X: pd.DataFrame, y: pd.Series, features: list[str]) -> pd.DataFrame:
    X0 = X.loc[y == 0, features]
    X1 = X.loc[y == 1, features]
    corr0 = X0.corr(method='spearman').fillna(0.0)
    corr1 = X1.corr(method='spearman').fillna(0.0)
    for feat in features:
        corr0.loc[feat, feat] = 1.0
        corr1.loc[feat, feat] = 1.0
    delta = corr1 - corr0

    mean_abs = (corr0.abs() + corr1.abs()) / 2.0
    dist = np.array(1 - mean_abs, dtype=float, copy=True)
    np.fill_diagonal(dist, 0.0)
    linkage_mat = linkage(squareform(dist, checks=False), method='average')
    order = leaves_list(linkage_mat)
    ordered_features = [features[i] for i in order]

    corr0 = corr0.loc[ordered_features, ordered_features]
    corr1 = corr1.loc[ordered_features, ordered_features]
    delta = delta.loc[ordered_features, ordered_features]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8))
    heat_specs = [
        (corr0, 'P1 / non-responder'),
        (corr1, 'P7 / responder'),
        (delta, 'delta (P7 - P1)'),
    ]
    for ax, (mat, title) in zip(axes, heat_specs):
        sns.heatmap(
            mat,
            ax=ax,
            cmap='coolwarm',
            vmin=-1,
            vmax=1,
            center=0,
            cbar=title == 'delta (P7 - P1)',
            square=True,
            xticklabels=True,
            yticklabels=True,
        )
        ax.set_title(title)
        ax.tick_params(axis='x', rotation=45, labelsize=8)
        ax.tick_params(axis='y', rotation=0, labelsize=8)
    fig.suptitle('Condition-specific feature correlation structure', y=1.02, fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'analysis3_condition_specific_correlations.png', bbox_inches='tight')
    fig.savefig(OUT_DIR / 'analysis3_condition_specific_correlations.pdf', bbox_inches='tight')
    plt.close(fig)

    corr0.to_csv(OUT_DIR / 'feature_correlations_p1.csv')
    corr1.to_csv(OUT_DIR / 'feature_correlations_p7.csv')
    delta.to_csv(OUT_DIR / 'feature_correlations_delta_p7_minus_p1.csv')
    return pd.DataFrame({'feature_order': ordered_features})


def plot_module_scores(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    Xz = X.copy()
    Xz = (Xz - Xz.mean(axis=0)) / (Xz.std(axis=0, ddof=0) + 1e-9)
    rows = []
    for module, feats in MODULES.items():
        score = Xz[feats].mean(axis=1)
        for idx, val in score.items():
            rows.append({
                'sample_idx': idx,
                'condition': int(y.loc[idx]),
                'condition_label': LABEL_MAP[int(y.loc[idx])],
                'module': module,
                'score': float(val),
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / 'module_scores_long.csv', index=False)

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    sns.boxplot(data=df, x='score', y='module', hue='condition_label', palette=[COND_COLORS[0], COND_COLORS[1]], showfliers=False, ax=ax)
    sns.stripplot(data=df.sample(min(len(df), 2500), random_state=42), x='score', y='module', hue='condition_label', dodge=True, alpha=0.12, size=1.8, palette=[COND_COLORS[0], COND_COLORS[1]], ax=ax)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], title='condition', loc='lower right', frameon=True)
    ax.set_title('Heuristic module scores across the 13-feature panel')
    ax.set_xlabel('module score (mean z-score across member features)')
    ax.set_ylabel('')
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'analysis3_module_scores.png', bbox_inches='tight')
    fig.savefig(OUT_DIR / 'analysis3_module_scores.pdf', bbox_inches='tight')
    plt.close(fig)
    return df


def write_summary(stability: pd.DataFrame, topk: pd.DataFrame, module_scores: pd.DataFrame) -> None:
    stable_feats = stability[stability['selection_frequency'] >= 0.8]['feature'].tolist()
    best_k_idx = int(topk['mean_auroc'].idxmax())
    best_k = int(topk.loc[best_k_idx, 'k'])
    best_auc = float(topk.loc[best_k_idx, 'mean_auroc'])
    threshold_auc = best_auc - 0.01
    near_best = topk[topk['mean_auroc'] >= threshold_auc].iloc[0]
    min_k_near_best = int(near_best['k'])

    module_summary = module_scores.groupby(['module', 'condition_label'])['score'].median().unstack()
    module_delta = (module_summary[LABEL_MAP[1]] - module_summary[LABEL_MAP[0]]).sort_values(ascending=False)

    summary = {
        'n_samples': int(len(module_scores['sample_idx'].unique())),
        'n_features_final_panel': int(len(stability)),
        'stability_features_ge_0_8': stable_feats,
        'best_k_by_auroc': best_k,
        'best_k_mean_auroc': best_auc,
        'smallest_k_within_0_01_of_best_auroc': min_k_near_best,
        'topk_features_at_min_k_within_0_01': topk.loc[topk['k'] == min_k_near_best, 'features'].iloc[0].split(', '),
        'module_median_delta_p7_minus_p1': module_delta.to_dict(),
    }
    (OUT_DIR / 'followup_13feature_summary.json').write_text(json.dumps(summary, indent=2))

    lines = [
        '# 13-feature follow-up analysis summary',
        '',
        '## 1. Stability selection',
        '',
        'Features selected in >= 80%% of the resampled elastic-net fits: %s.' % (', '.join(stable_feats) if stable_feats else 'none'),
        '',
        '## 2. Top-k incremental performance',
        '',
        'Best mean AUROC was %.3f at k = %d.' % (best_auc, best_k),
        'The smallest subset within 0.01 AUROC of the best model used k = %d features: %s.' % (
            min_k_near_best,
            ', '.join(summary['topk_features_at_min_k_within_0_01']),
        ),
        '',
        '## 3. Correlation/module structure',
        '',
        'Module median score differences (P7 - P1):',
    ]
    for module, delta in module_delta.items():
        lines.append('- %s: %.3f' % (module, float(delta)))
    lines.append('')
    lines.append('Note: module groupings are heuristic, intended for interpretation rather than formal pathway assignment.')
    (OUT_DIR / 'followup_13feature_summary.md').write_text('\n'.join(lines) + '\n')

    doc = Document()
    doc.add_heading('13-feature follow-up analysis summary', level=1)
    for line in lines[2:]:
        if line.startswith('## '):
            doc.add_heading(line.replace('## ', ''), level=2)
        elif line.startswith('- '):
            doc.add_paragraph(line[2:], style='List Bullet')
        elif line.strip() == '':
            continue
        else:
            doc.add_paragraph(line)
    doc.save(OUT_DIR / 'followup_13feature_summary.docx')


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup()
    X, y, features = load_data()

    stability_path = OUT_DIR / 'stability_selection_summary.csv'
    topk_path = OUT_DIR / 'topk_incremental_performance.csv'

    if stability_path.exists():
        stability = pd.read_csv(stability_path)
    else:
        stability = run_stability_selection(X, y, features)
        plot_stability(stability)

    if not (OUT_DIR / 'analysis1_stability_selection.png').exists():
        plot_stability(stability)

    if topk_path.exists():
        topk = pd.read_csv(topk_path)
    else:
        topk = run_topk_analysis(X, y, stability)
        plot_topk(topk)

    if not (OUT_DIR / 'analysis2_topk_incremental_performance.png').exists():
        plot_topk(topk)

    order_df = plot_correlation_structure(X, y, features)
    module_scores = plot_module_scores(X, y)
    order_df.to_csv(OUT_DIR / 'correlation_feature_order.csv', index=False)

    write_summary(stability, topk, module_scores)
    print('Wrote', OUT_DIR)


if __name__ == '__main__':
    main()
