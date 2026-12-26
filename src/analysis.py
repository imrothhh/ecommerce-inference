"""Reproducible session-level inferential analysis; no prediction deployment."""
from pathlib import Path
import io
import json
import hashlib
import zipfile
from urllib.request import urlopen
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep, proportion_confint
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'https://archive.ics.uci.edu/static/public/468/online%2Bshoppers%2Bpurchasing%2Bintention%2Bdataset.zip'
MONTHS = ['Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
EXPECTED = ['Administrative', 'Administrative_Duration', 'Informational', 'Informational_Duration',
            'ProductRelated', 'ProductRelated_Duration', 'BounceRates', 'ExitRates', 'PageValues',
            'SpecialDay', 'Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType',
            'VisitorType', 'Weekend', 'Revenue']

def validate_source(source):
    """Validate the fixed study cohort before deriving fields or writing outputs."""
    df = source.copy()
    if list(df.columns) != EXPECTED or len(df) != 12330:
        raise ValueError('Unexpected source schema or row count; inspect before analysis.')
    if df.isna().any().any():
        raise ValueError('Missing data requires an explicit handling decision.')
    for col in ['Revenue', 'Weekend']:
        mapping = {'true': 1, 'false': 0, '1': 1, '0': 0}
        converted = df[col].astype(str).str.lower().map(mapping)
        if converted.isna().any():
            raise ValueError(f'Invalid Boolean values: {col}')
        df[col] = converted.astype(int)
    if set(df.Month) != set(MONTHS):
        raise ValueError('Unexpected or missing month labels.')
    if set(df.VisitorType) != {'New_Visitor', 'Returning_Visitor', 'Other'}:
        raise ValueError('Unexpected or missing visitor categories.')
    numeric = [c for c in EXPECTED if c not in ['Month', 'VisitorType']]
    for col in numeric:
        if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            raise ValueError(f'Expected numeric values: {col}')
    if not np.isfinite(df[numeric].to_numpy()).all() or (df[numeric] < 0).any().any():
        raise ValueError('Invalid numeric values.')
    for col in ['BounceRates', 'ExitRates', 'SpecialDay']:
        if not df[col].between(0, 1).all():
            raise ValueError(f'Rate outside [0,1]: {col}')
    for col in ['Administrative', 'Informational', 'ProductRelated', 'OperatingSystems', 'Browser', 'Region', 'TrafficType']:
        if not np.equal(df[col], np.floor(df[col])).all():
            raise ValueError(f'Non-integer count/code: {col}')
    for col in ['OperatingSystems', 'Browser', 'Region', 'TrafficType']:
        if (df[col] < 1).any():
            raise ValueError(f'Category codes must be positive: {col}')
    if set(df.Revenue) != {0, 1}:
        raise ValueError('Both purchase outcomes are required for inference.')
    return df


def load_data():
    for folder in ['data/raw', 'data/processed', 'outputs/tables', 'outputs/figures', 'reports', 'notebooks']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    raw = ROOT / 'data/raw/online_shoppers_intention.csv'
    if not raw.exists():
        with urlopen(SOURCE, timeout=90) as response:
            with zipfile.ZipFile(io.BytesIO(response.read())) as archive:
                payload = archive.read('online_shoppers_intention.csv')
        # Validate before caching, so interrupted or invalid downloads cannot poison later runs.
        validate_source(pd.read_csv(io.BytesIO(payload)))
        temporary = raw.with_suffix('.csv.tmp')
        temporary.write_bytes(payload)
        temporary.replace(raw)
    df = validate_source(pd.read_csv(raw))
    duplicates = int(df.duplicated().sum())
    # Identical feature vectors do not establish duplicate sessions; no session IDs exist.
    df['SessionID'] = np.arange(1, len(df) + 1)
    df['ProductMinutes'] = df.ProductRelated_Duration / 60
    df['Log2ProductDuration'] = np.log2(1 + df.ProductRelated_Duration)
    df['Log2ProductPages'] = np.log2(1 + df.ProductRelated)
    df['ExitRate10pp'] = df.ExitRates / .1
    df.to_csv(ROOT / 'data/processed/shoppers_clean.csv', index=False)
    audit = dict(rows=len(df), purchases=int(df.Revenue.sum()), missing_cells=int(df.isna().sum().sum()),
                 identical_feature_rows=duplicates, dropped_rows=0, source_url=SOURCE,
                 raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                 generated_utc=datetime.now(timezone.utc).isoformat(),
                 duplicate_policy='Retain identical vectors: distinct sessions may have identical values.',
                 session_id='Generated row identifier; not a source user identifier.')
    (ROOT / 'outputs/data_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    return df, audit

def analyze(df):
    tables = ROOT / 'outputs/tables'
    results = []
    def add(question, method, statistic, p, estimate, low=np.nan, high=np.nan, unit=''):
        results.append(dict(question=question, method=method, statistic=float(statistic), p_value=float(p),
                            estimate=float(estimate), ci_low=float(low), ci_high=float(high), effect_unit=unit))
    counts = df.groupby('VisitorType').Revenue.agg(['sum', 'count', 'mean'])
    counts['ci_low'], counts['ci_high'] = proportion_confint(counts['sum'], counts['count'], method='wilson')
    counts.to_csv(tables / 'visitor_purchase_rates.csv')
    new, old = counts.loc['New_Visitor'], counts.loc['Returning_Visitor']
    z, p = proportions_ztest([new['sum'], old['sum']], [new['count'], old['count']])
    ci = confint_proportions_2indep(int(new['sum']), int(new['count']), int(old['sum']), int(old['count']), method='newcomb')
    add('RQ1 Visitor purchase rates', 'Two-proportion Z', z, p, new['mean']-old['mean'], *ci, 'New minus returning probability')
    a = df.loc[df.Revenue.eq(1), 'ProductRelated_Duration'].to_numpy()
    b = df.loc[df.Revenue.eq(0), 'ProductRelated_Duration'].to_numpy()
    t = stats.ttest_ind(a, b, equal_var=False)
    se2a, se2b = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b)
    dof = (se2a+se2b)**2/(se2a**2/(len(a)-1)+se2b**2/(len(b)-1))
    delta = a.mean()-b.mean()
    margin = stats.t.ppf(.975, dof)*np.sqrt(se2a+se2b)
    add('RQ2 Product browsing time', 'Welch independent t', t.statistic, t.pvalue, delta, delta-margin, delta+margin, 'Purchased minus non-purchased seconds')
    pooled = np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
    hedges_g = delta/pooled*(1-3/(4*(len(a)+len(b))-9))
    weekend = pd.crosstab(df.Weekend, df.Revenue).reindex(index=[0,1], columns=[0,1], fill_value=0)
    chi, p, _, expected = stats.chi2_contingency(weekend, correction=False)
    add('RQ3 Weekend association', 'Pearson chi-square', chi, p, np.sqrt(chi/len(df)), unit="Cramer's V")
    weekend.to_csv(tables / 'weekend_contingency.csv')
    month = df.groupby('Month').ProductRelated_Duration.agg(['count','mean','median','std']).reindex(MONTHS)
    month.to_csv(tables / 'monthly_duration.csv')
    groups = [df.loc[df.Month.eq(m), 'ProductRelated_Duration'].to_numpy() for m in MONTHS]
    anova = anova_oneway(groups, use_var='unequal')
    grand = df.ProductRelated_Duration.mean()
    eta = sum(len(g)*(g.mean()-grand)**2 for g in groups)/sum(((df.ProductRelated_Duration-grand)**2))
    add('RQ4 Monthly browsing time', 'Welch one-way ANOVA', anova.statistic, anova.pvalue, eta, unit='Descriptive eta squared (raw durations)')
    ols = smf.ols('ProductRelated_Duration ~ ProductRelated', data=df).fit(cov_type='HC3')
    ci = ols.conf_int().loc['ProductRelated']
    add('RQ5 Pages and browsing time', 'OLS with HC3 covariance', ols.tvalues['ProductRelated'], ols.pvalues['ProductRelated'], ols.params['ProductRelated'], *ci, 'Seconds per additional product page')
    # Predefined small inference model. PageValues is transaction-linked; omit it.
    formula = ('Revenue ~ Log2ProductDuration + ExitRate10pp + Weekend + '
               'C(VisitorType, Treatment(reference="Returning_Visitor")) + C(Month, Treatment(reference="May"))')
    logit = smf.logit(formula, data=df).fit(disp=False, maxiter=200, cov_type='HC0')
    if not logit.mle_retvals['converged']:
        raise RuntimeError('Logistic model did not converge.')
    restriction = np.eye(len(logit.params))[1:]
    joint = logit.wald_test(restriction, scalar=True)
    add('RQ6 Adjusted purchasing associations', 'Joint logistic Wald (HC0)', joint.statistic, joint.pvalue, np.nan, unit='Joint test of all non-intercept coefficients')
    coefficients = pd.DataFrame({'coefficient':logit.params, 'odds_ratio':np.exp(logit.params),
                                 'ci_low':np.exp(logit.conf_int()[0]), 'ci_high':np.exp(logit.conf_int()[1]),
                                 'p_value':logit.pvalues})
    coefficients['p_holm_exploratory'] = np.nan
    mask = coefficients.index != 'Intercept'
    coefficients.loc[mask, 'p_holm_exploratory'] = multipletests(coefficients.loc[mask, 'p_value'], method='holm')[1]
    coefficients.to_csv(tables / 'logistic_odds_ratios.csv')
    result = pd.DataFrame(results)
    result['p_holm'] = multipletests(result.p_value, method='holm')[1]
    result['reject_holm_05'] = result.p_holm < .05
    result.to_csv(tables / 'hypothesis_tests.csv', index=False)
    # Sensitivity checks: different estimands, explicitly exploratory.
    mw = stats.mannwhitneyu(a, b, alternative='two-sided')
    kw = stats.kruskal(*groups)
    classical = stats.f_oneway(*groups)
    levene = stats.levene(*groups, center='median')
    bp = het_breuschpagan(ols.resid, ols.model.exog)
    logols = smf.ols('Log2ProductDuration ~ Log2ProductPages', data=df).fit(cov_type='HC3')
    vif = pd.DataFrame({'term':logit.model.exog_names,
                        'VIF':[variance_inflation_factor(logit.model.exog, i) for i in range(logit.model.exog.shape[1])]})
    vif.to_csv(tables / 'logistic_vif.csv', index=False)
    diagnostics = dict(welch_t_df=dof, hedges_g=hedges_g, min_expected_weekend=float(expected.min()),
                       monthly_levene_p=float(levene.pvalue), classical_anova_p=float(classical.pvalue),
                       kruskal_wallis_h=float(kw.statistic), kruskal_wallis_p=float(kw.pvalue),
                       mann_whitney_p=float(mw.pvalue), rank_biserial_purchased_higher=float(2*mw.statistic/(len(a)*len(b))-1),
                       ols_r_squared=float(ols.rsquared), breusch_pagan_p=float(bp[1]),
                       loglog_slope=float(logols.params['Log2ProductPages']), loglog_p=float(logols.pvalues['Log2ProductPages']),
                       logistic_converged=bool(logit.mle_retvals['converged']),
                       logistic_design_rank=int(np.linalg.matrix_rank(logit.model.exog)),
                       logistic_parameters=len(logit.params), max_vif_nonintercept=float(vif.loc[vif.term.ne('Intercept'), 'VIF'].max()),
                       logistic_condition_number=float(np.linalg.cond(logit.model.exog)))
    (ROOT/'outputs/diagnostics.json').write_text(json.dumps(diagnostics, indent=2), encoding='utf-8')
    (tables/'linear_model.txt').write_text(ols.summary().as_text(), encoding='utf-8')
    (tables/'logistic_model.txt').write_text(logit.summary().as_text(), encoding='utf-8')
    df.groupby('Revenue').ProductRelated_Duration.agg(['count','mean','median','std']).to_csv(tables/'duration_by_purchase.csv')
    df.describe(include='all').to_csv(tables/'descriptive_statistics.csv')
    return dict(tests=result, visitors=counts, months=month, coefficients=coefficients, diagnostics=diagnostics, ols=ols, logit=logit)

def plot_results(df, r):
    sns.set_theme(style='whitegrid', palette=['#087e8b', '#ed8b45'], font_scale=1.05)
    out = ROOT/'outputs/figures'
    def save(fig, name):
        fig.savefig(out/name, dpi=170, bbox_inches='tight'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4.5))
    v = r['visitors'].reindex(['New_Visitor','Returning_Visitor','Other'])
    ax.bar(['New','Returning','Other'], 100*v['mean'], color=['#087e8b','#25445a','#ed8b45'])
    ax.errorbar(range(3),100*v['mean'],yerr=100*np.array([v['mean']-v.ci_low,v.ci_high-v['mean']]),fmt='none',color='black',capsize=5)
    ax.set(ylabel='Sessions with purchase (%)',title='Purchase rates by visitor type | 95% Wilson intervals')
    save(fig,'visitor_rates.png')
    fig, ax = plt.subplots(figsize=(8,4.5))
    sns.histplot(data=df,x='Log2ProductDuration',hue='Revenue',stat='density',common_norm=False,bins=45,element='step',ax=ax)
    ax.set(xlabel='log2(1 + product browsing seconds)',title='Browsing duration is skewed; groups overlap')
    save(fig,'duration_distribution.png')
    fig, ax = plt.subplots(figsize=(8,4.5))
    m=r['months']; err=stats.t.ppf(.975,m['count']-1)*m['std']/np.sqrt(m['count'])
    ax.errorbar(m.index,m['mean']/60,yerr=err/60,fmt='o-',capsize=4,color='#087e8b')
    ax.set(ylabel='Mean product browsing minutes',title='Monthly means | pointwise 95% t intervals')
    save(fig,'monthly_duration.png')
    fig, ax = plt.subplots(figsize=(8,4.5))
    ax.hexbin(df.ProductRelated,df.ProductRelated_Duration/60,gridsize=45,mincnt=1,bins='log',cmap='Blues')
    x=np.linspace(0,df.ProductRelated.max(),100)
    ax.plot(x,(r['ols'].params['Intercept']+r['ols'].params['ProductRelated']*x)/60,color='#ed8b45',label='OLS mean fit')
    ax.set(xlabel='Product pages',ylabel='Product browsing minutes',title='More pages accompany longer sessions'); ax.legend()
    save(fig,'pages_duration.png')
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    axes[0].scatter(r['ols'].fittedvalues,r['ols'].resid,s=3,alpha=.15)
    axes[0].axhline(0,color='black',lw=1); axes[0].set(xlabel='Fitted seconds',ylabel='Residual seconds',title='Residual spread and shape')
    sm.qqplot(r['ols'].resid,line='s',ax=axes[1]); axes[1].set_title('Residual Q-Q plot')
    fig.tight_layout(); save(fig,'ols_diagnostics.png')
    fig, ax=plt.subplots(figsize=(8,4.5))
    terms=['Log2ProductDuration','ExitRate10pp','Weekend']
    c=r['coefficients'].loc[terms]
    ax.errorbar(c.odds_ratio,range(3),xerr=[c.odds_ratio-c.ci_low,c.ci_high-c.odds_ratio],fmt='o',capsize=4,color='#087e8b')
    ax.set_yticks(range(3),['Doubling of (1 + duration)','Exit rate +10 pp','Weekend vs weekday'])
    ax.axvline(1,color='gray',ls='--'); ax.set(xscale='log',xlabel='Adjusted odds ratio (log scale)',title='Selected adjusted associations | pointwise 95% intervals')
    save(fig,'adjusted_odds.png')

def run():
    df,audit=load_data(); r=analyze(df); plot_results(df,r)
    return df,audit,r

if __name__ == '__main__':
    frame,audit,result=run()
    print(result['tests'].to_string(index=False))
