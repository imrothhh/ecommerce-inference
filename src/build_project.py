"""Generate the executed notebook, formal report, slides, and verification record."""
from pathlib import Path
import sys
import json
import html
import importlib.metadata
import zipfile
import numpy as np
import pandas as pd
from scipy import stats
import nbformat as nbf
from nbclient import NotebookClient
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pptx import Presentation
from pptx.util import Inches as PInches, Pt as PPt
from pptx.dml.color import RGBColor as PColor
from analysis import ROOT, run

TITLE='E-commerce Customer Purchasing Behavior'
SUBTITLE='An Inferential Statistical Analysis'
SOURCE_PAGE='https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset'

def ptext(p):
    return '<0.001' if p < .001 else f'{p:.4f}'

HYPOTHESES = [
    ('RQ1', 'Do new and returning visitors have different purchase rates?', 'Their purchase probabilities are equal.', 'Two-proportion Z-test; Other excluded from this contrast.'),
    ('RQ2', 'Do purchased and non-purchased sessions differ in mean product browsing time?', 'The two population means are equal.', 'Welch independent t-test on raw seconds.'),
    ('RQ3', 'Is purchase occurrence associated with weekend visiting?', 'Weekend status and purchase occurrence are independent.', 'Pearson chi-square test on the 2 x 2 contingency table.'),
    ('RQ4', 'Does mean product browsing time differ across recorded months?', 'All recorded monthly population means are equal.', 'Welch one-way ANOVA; ordinary ANOVA and Kruskal-Wallis as sensitivity checks.'),
    ('RQ5', 'Is the number of product pages associated with product browsing time?', 'The simple linear regression slope is zero.', 'OLS on raw seconds with HC3 robust covariance.'),
    ('RQ6', 'Are selected browsing and visitor characteristics jointly associated with purchasing after adjustment?', 'All non-intercept coefficients in the specified logistic model are zero.', 'Joint Wald test with HC0 covariance; individual terms are exploratory.')]

def verify_analysis(df, audit, r):
    checks=[]
    def check(name, passed):
        checks.append({'check':name,'passed':bool(passed)})
        if not passed:
            raise AssertionError(name)
    check('Source dimensions and purchased totals',len(df)==12330 and df.Revenue.sum()==1908)
    check('No missing or nonfinite numeric values',not df.isna().any().any() and np.isfinite(df.select_dtypes('number')).all().all())
    clean=pd.read_csv(ROOT/'data/processed/shoppers_clean.csv')
    check('Clean CSV round-trip preserves rows and purchase outcomes',len(clean)==len(df) and clean.Revenue.equals(df.Revenue))
    check('Generated session keys are unique',df.SessionID.is_unique)
    v=r['visitors'].loc[['New_Visitor','Returning_Visitor']]
    contingency=np.column_stack([v['sum'],v['count']-v['sum']])
    chi=stats.chi2_contingency(contingency,correction=False)
    check('Independent chi-square reproduces squared proportion Z',np.isclose(chi.statistic,r['tests'].iloc[0].statistic**2))
    t=r['tests'].iloc[1]
    check('Welch CI and test agree on zero exclusion',(t.ci_low>0 or t.ci_high<0)==(t.p_value<.05))
    check('Weekend expected cells exceed five',r['diagnostics']['min_expected_weekend']>=5)
    slope=np.polyfit(df.ProductRelated,df.ProductRelated_Duration,1)[0]
    check('Independent least-squares slope matches OLS',np.isclose(slope,r['tests'].iloc[4].estimate))
    check('Six main tests with valid Holm adjustment',len(r['tests'])==6 and r['tests'].p_holm.between(0,1).all() and (r['tests'].p_holm>=r['tests'].p_value).all())
    check('Logistic convergence and full design rank',r['diagnostics']['logistic_converged'] and r['diagnostics']['logistic_design_rank']==r['diagnostics']['logistic_parameters'])
    check('Logistic solution has near-zero likelihood score',np.max(np.abs(r['logit'].model.score(r['logit'].params)))<1e-4)
    check('Logistic fitted probabilities strictly between zero and one',np.all((r['logit'].predict()>0)&(r['logit'].predict()<1)))
    check('Odds ratios reproduce exponentiated coefficients',np.allclose(r['coefficients'].odds_ratio,np.exp(r['coefficients'].coefficient)))
    return checks

def make_notebook():
    cells=[]
    def md(s): cells.append(nbf.v4.new_markdown_cell(s))
    def code(s): cells.append(nbf.v4.new_code_cell(s))
    md(f'# {TITLE}\nWhat do browsing sessions tell us about purchasing? This notebook checks six questions using the UCI Online Shoppers dataset. Run the cells in order.')
    code("from pathlib import Path\nimport sys\nROOT = Path.cwd() if (Path.cwd() / 'src').exists() else Path.cwd().parent\nsys.path.insert(0, str(ROOT / 'src'))\nfrom IPython.display import display, Image, Markdown\nfrom analysis import load_data, analyze, plot_results\nfrom build_project import verify_analysis")
    md('## 1. Data\nDataset: [UCI Online Shoppers Purchasing Intention](https://doi.org/10.24432/C5F88Q). Files: [raw CSV](../data/raw/online_shoppers_intention.csv) and [cleaned CSV](../data/processed/shoppers_clean.csv).\n\nKeep every session, including identical rows: matching values do not prove that a session was recorded twice. Revenue is 1 for a purchase and 0 otherwise. Browsing time is measured in seconds.')
    code("df, audit = load_data()\nprint(f'{len(df):,} sessions | {df.Revenue.sum():,} purchases ({df.Revenue.mean():.1%})')\nprint(f\"{audit['missing_cells']} missing values | {audit['identical_feature_rows']} identical rows retained\")\ndisplay(df[['VisitorType', 'Month', 'ProductRelated', 'ProductRelated_Duration', 'Revenue']].head(3))")
    md('## 2. Test six questions\nEach null hypothesis states that there is no difference or association. Use two-sided tests where applicable, a 5% threshold, and Holm correction across the six tests.\n\n| Question | Null hypothesis | Method |\n| --- | --- | --- |\n| New vs returning visitors | Equal purchase rates | Two-proportion Z |\n| Buyers vs non-buyers | Equal mean browsing time | Welch t-test |\n| Weekend visits | Purchase and weekend are independent | Chi-square |\n| Recorded months | Equal mean browsing time | Welch ANOVA |\n| Product pages | Zero duration slope | OLS, HC3 errors |\n| Adjusted predictors | All non-intercept coefficients are zero | Joint logistic Wald, HC0 errors |\n\nThe analysis was not preregistered. The questions and full calculations are in `src/analysis.py`.')
    code("results = analyze(df)\nplot_results(df, results)\ntests = results['tests']\nsummary = tests[['question', 'method', 'statistic', 'p_holm']].copy()\nsummary['p_holm'] = summary['p_holm'].map(lambda p: f'{p:.2e}')\nsummary['Decision (5%)'] = tests.reject_holm_05.map({True: 'Reject H0', False: 'Do not reject H0'})\ndisplay(summary.round({'statistic': 3}).set_index('question'))")
    md('## 3. New and returning visitors\nCompare purchase rates and the 95% confidence intervals. The small Other group is shown in the chart but excluded from this comparison.')
    code("q = tests.iloc[0]\ndisplay(Image(filename=str(ROOT / 'outputs/figures/visitor_rates.png'), width=620))\nprint(f'New visitors: {results[\"visitors\"].loc[\"New_Visitor\", \"mean\"]:.1%}; returning: {results[\"visitors\"].loc[\"Returning_Visitor\", \"mean\"]:.1%}.')\nprint(f'Difference: {100*q.estimate:.2f} percentage points (95% CI {100*q.ci_low:.2f} to {100*q.ci_high:.2f}).')")
    md('## 4. Browsing time, weekends, and months\nMean browsing time can be pulled up by a few long sessions, so check medians too. The monthly test checks whether all means are equal; it does not identify which pairs differ.')
    code("display(df.groupby('Revenue').ProductMinutes.agg(['mean', 'median']).rename(index={0: 'No purchase', 1: 'Purchase'}).round(2))\nq = tests.iloc[1]\nprint(f'Buyers browsed {q.estimate/60:.2f} minutes longer on average (95% CI {q.ci_low/60:.2f} to {q.ci_high/60:.2f}).')\nprint(f'Weekend association: Cramer V = {tests.iloc[2].estimate:.3f}; the association is small.')\ndisplay(Image(filename=str(ROOT / 'outputs/figures/monthly_duration.png'), width=620))")
    md('## 5. Pages and adjusted purchasing associations\nThe logistic model adjusts for duration, exit rate, weekend, visitor type, and month (returning visitors and May are the reference groups). PageValues is excluded because it is transaction-linked; page count is omitted because it closely relates to duration. Odds ratios describe odds, not purchase probabilities.')
    code("q = tests.iloc[4]\nprint(f'Each extra product page was associated with {q.estimate:.2f} more browsing seconds (95% CI {q.ci_low:.2f} to {q.ci_high:.2f}).')\nterms = ['Log2ProductDuration', 'ExitRate10pp', 'Weekend']\ndisplay(results['coefficients'].loc[terms, ['odds_ratio', 'ci_low', 'ci_high']].round(3))\ndisplay(Image(filename=str(ROOT / 'outputs/figures/adjusted_odds.png'), width=620))")
    md('## 6. Quick checks\nCheck the calculations independently and confirm that the logistic model converged. All intervals are pointwise 95% intervals. Individual logistic tests use a separate exploratory Holm correction. Rank tests and other sensitivity checks are saved in `outputs/diagnostics.json`.')
    code("checks = verify_analysis(df, audit, results)\nprint(f'{len(checks)} analysis checks passed.')\nprint(f\"OLS R-squared: {results['diagnostics']['ols_r_squared']:.3f}\")\nprint(f\"Logistic model converged: {results['diagnostics']['logistic_converged']}\")")
    md('## Takeaway\nNew visitors bought more often, and purchased sessions had longer browsing times. The weekend association was small. These patterns are useful starting points for further study, but they do not show cause and effect.\n\nThe data cover one retailer and ten months. Skewed times, unusual sessions, and untested model shape may affect results; user independence cannot be checked from the supplied IDs. Test the findings on new data before making business changes.\n\nSource: Sakar & Kastro (2018), [UCI Online Shoppers Purchasing Intention](https://doi.org/10.24432/C5F88Q), CC BY 4.0.')
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':sys.version.split()[0]}})
    # Use this interpreter even when a globally installed kernel points elsewhere.
    from jupyter_client import KernelManager
    km=KernelManager(kernel_name='python3')
    km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    try:
        NotebookClient(nb, timeout=300, km=km, resources={'metadata':{'path':str(ROOT)}}).execute()
    finally:
        if km.has_kernel:
            km.shutdown_kernel(now=True)
    nbf.validate(nb)
    nbf.write(nb, ROOT/'notebooks/ecommerce_analysis.ipynb')
    return nb

def report_sections(df,audit,r,checks):
    tests=r['tests']; d=r['diagnostics']; v=r['visitors']; c=r['coefficients']
    q1,q2,q3,q4,q5,q6=[tests.iloc[i] for i in range(6)]
    sections=[]
    def heading(text,level=1): sections.append(('heading',(text,level)))
    def para(text): sections.append(('paragraph',text))
    def table(headers,rows,caption): sections.append(('table',(headers,rows,caption)))
    def figure(name,caption): sections.append(('figure',(name,caption)))
    heading('1. Introduction')
    para('Some online shopping visits end in a purchase, while many do not. This project asks whether those visits differ in visitor type, browsing time, and timing. Six statistical tests are used to compare the groups and describe the uncertainty in the results.')
    heading('1.1 Purpose',2)
    para('The purpose is to apply inferential statistics to a real shopping dataset. Each row represents one browsing session. The analysis looks for associations with purchasing; it cannot show that a visitor characteristic causes a purchase.')
    heading('1.2 Objectives',2)
    para('The main objectives are to check the data, compare purchase rates and browsing patterns, and test six research questions. Results are reported with effect sizes, confidence intervals where available, and p-values adjusted for multiple testing. The notebook records the calculations so they can be repeated.')
    heading('2. Methodology')
    heading('2.1 Technology and Libraries',2)
    heading('2.1.1 Technology',3)
    para('Python provides the analysis environment. A Jupyter notebook records code, results, and interpretation. Local CSV files preserve the raw and processed data. Word, HTML, and Markdown versions support report editing and reading; PowerPoint supports classroom presentation. A local virtual environment isolates additional project dependencies.')
    heading('2.1.2 Libraries',3)
    table(['Library','Role'],[['pandas / NumPy','Tabular preparation, summaries, numerical transformations'],['SciPy','Classical tests, confidence interval calculations, sensitivity tests'],['statsmodels','Proportion inference, Welch ANOVA, OLS, logistic regression, Holm adjustment'],['Matplotlib / seaborn','Exploratory plots, regression diagnostics, interval charts'],['nbformat / nbclient','Notebook creation, schema validation, full execution'],['python-docx / python-pptx','Formal report and presentation generation']], 'Table 1. Analysis libraries and their purposes.')
    heading('2.2 Process/Workflow & Dataset Eligibility',2)
    para('Data: UCI Online Shoppers Purchasing Intention Dataset, https://doi.org/10.24432/C5F88Q. The raw file is data/raw/online_shoppers_intention.csv; the cleaned file is data/processed/shoppers_clean.csv. The dataset contains 12,330 sessions, with Revenue recording whether each session ended in a purchase.')
    para('The workflow downloads the UCI source once, validates its schema, creates a cleaned copy, computes descriptive summaries, runs the six tests, evaluates model diagnostics, and generates the deliverables. The analysis uses a two-sided significance level of 0.05 where applicable. Holm correction controls family-wise error across the six main tests. Coefficient-level logistic p-values receive a separate exploratory Holm correction. All reported 95% confidence intervals are pointwise, not simultaneous. This secondary analysis is specified in code but was not externally preregistered.')
    table(['Scope / eligibility item','Observed value / rule'],[['Source','UCI Online Shoppers Purchasing Intention Dataset'],['Raw sessions',str(audit['rows'])],['Purchase / no purchase',f"{audit['purchases']:,} / {audit['rows']-audit['purchases']:,}"],['Predictors / outcome','17 source features / Revenue'],['Missing cells',str(audit['missing_cells'])],['Identical feature rows',f"{audit['identical_feature_rows']} retained; no source session identifier"],['Eligible sessions','12,330; no rows dropped'],['RQ1 subset',f"{int(v.loc['New_Visitor','count']+v.loc['Returning_Visitor','count']):,} new/returning sessions; Other omitted only for this test"],['Month coverage','Ten recorded months; January and April absent']], 'Table 2. Dataset scope and eligibility.')
    para('All source sessions are eligible. Invalid values cause the build to stop rather than be silently repaired. Boolean fields are encoded as 0/1. Product duration remains in seconds for mean comparisons; minutes are used in selected figures. Derived regression fields are log2(1 + product seconds), log2(1 + product pages), and exit rate divided by 0.10. Extreme values are retained and discussed.')
    table(['Question','Null hypothesis','Primary method'],[[q, null, method] for q,question,null,method in HYPOTHESES],'Table 3. Six research hypotheses and methods. Each alternative states that the null does not hold.')
    para('RQ1 compares purchase probabilities; RQ2 compares group means; RQ3 evaluates a categorical association; RQ4 compares monthly means; RQ5 tests a simple linear slope; RQ6 tests all selected logistic predictors jointly. Welch methods allow unequal variances. HC3 covariance supports OLS inference and HC0 supports logistic inference under the specified models. Rank tests provide exploratory sensitivity checks with different estimands.')
    heading('3. Implementation')
    heading('3.1 Key Features',2)
    para('The project provides source provenance, explicit validation, six inferential analyses, reproducible figures and result tables, an executed notebook, and automated numerical cross-checks. Purchase probabilities include Wilson intervals, the new-minus-returning difference uses a Newcombe interval, and the raw duration difference uses a Welch interval. The ANOVA includes descriptive eta squared and the categorical association includes Cramer’s V. Omnibus effect sizes have no confidence interval in this implementation; the joint logistic test has no single scalar effect size.')
    heading('3.2 System Architecture and Dataset',2)
    para('The local file-based architecture follows: UCI source → raw CSV → validation and feature derivation → clean CSV → statistical analysis → result tables and figures → notebook, report, and slides. A build script coordinates this sequence. The data audit records the raw file digest, source URL, row counts, and generation time. No database or scheduled service is required for this fixed course dataset.')
    para('The logistic model adjusts for log2(1 + product browsing seconds), exit rate per ten percentage points, weekend status, visitor type, and month. Returning visitors and May are reference categories. PageValues is excluded because its definition is linked to transactions. Product page count is excluded from this adjusted model because it is closely related to duration. The Other visitor category is retained in the adjusted analysis, with potentially imprecise estimates due to its small size. The duration coefficient describes a doubling of duration plus one, not an exact doubling of raw duration. Odds ratios describe odds, not probabilities.')
    heading('3.3 Project Structure',2)
    table(['Location','Purpose'],[['data/raw/','Unmodified UCI source CSV'],['data/processed/','Clean dataset with derived fields'],['src/analysis.py','Validation, tests, regressions, diagnostics, plots'],['src/build_project.py','Numerical verification and deliverable generation'],['notebooks/','Executed Jupyter notebook'],['outputs/','Audit, verification, tables, figures, environment versions'],['reports/','Formal report in Word, HTML, Markdown; 10-slide deck'],['requirements.txt','Python dependency specifications']], 'Table 4. Project structure.')
    heading('3.4 Project Timeline',2)
    table(['Suggested phase','Activities'],[['Day 1','Confirm questions, acquire data, validate, explore distributions'],['Day 2','Run tests, regressions, diagnostics, and sensitivity analyses'],['Day 3','Interpret results and review the notebook and report'],['Day 4 (optional)','Refine slides and rehearse the presentation']], 'Table 5. Suggested 2–4 day student workflow; not a claim of elapsed development time.')
    heading('3.5 Backup and Recovery',2)
    para('The raw dataset is kept separately from its processed copy, and source provenance includes a SHA-256 digest. Preserve the entire project folder, excluding the replaceable virtual environment, in a separate location for backup. A backup service or external backup has not been configured. To recover generated outputs, recreate the environment from requirements.txt and run .\\.venv\\Scripts\\python.exe src\\build_project.py; the cached raw CSV supports an offline rebuild after dependencies are installed. If the raw file is lost, the build downloads it again. The digest supports integrity comparison but does not authenticate the original download. Concurrent builds are not supported.')
    heading('4. Results and Testing')
    heading('4.1 Functional Verification',2)
    para('Verification checks compare source dimensions and purchase counts, validate cleaned data, and independently reproduce key numerical results. The two-proportion statistic is cross-checked against an equivalent chi-square statistic; the OLS slope is cross-checked using a separate least-squares calculation. Model checks assess logistic convergence, full design rank, fitted probability bounds, and the likelihood score. The notebook is executed from top to bottom and validated against the notebook schema. These checks assess computational correctness; they do not establish representativeness or causal validity.')
    table(['Verification target','Outcome'],[[x['check'],'Passed' if x['passed'] else 'Failed'] for x in checks], 'Table 6. Executed functional and analytical verification checks.')
    heading('4.2 Analytical Findings',2)
    para(f"The dataset contains {len(df):,} sessions, including {int(df.Revenue.sum()):,} purchases ({df.Revenue.mean():.2%}). New visitors purchased in {v.loc['New_Visitor','mean']:.2%} of sessions, compared with {v.loc['Returning_Visitor','mean']:.2%} for returning visitors. The difference was {100*q1.estimate:.2f} percentage points (95% CI {100*q1.ci_low:.2f} to {100*q1.ci_high:.2f}; Holm p {ptext(q1.p_holm)}). This is an unadjusted association, not evidence that visitor status causes purchasing.")
    figure('visitor_rates.png','Figure 1. Purchase rates with pointwise 95% Wilson confidence intervals.')
    duration=df.groupby('Revenue').ProductRelated_Duration.mean()
    para(f"Purchased sessions averaged {duration[1]/60:.2f} product browsing minutes, compared with {duration[0]/60:.2f} for sessions without purchase. The difference was {q2.estimate/60:.2f} minutes (95% CI {q2.ci_low/60:.2f} to {q2.ci_high/60:.2f}; Holm p {ptext(q2.p_holm)}). Hedges’ g was {d['hedges_g']:.3f}. The distribution is strongly skewed, so means should be read alongside medians and the distribution plot. The exploratory Mann–Whitney p-value was {ptext(d['mann_whitney_p'])}; this tests rank tendency rather than the same mean difference.")
    figure('duration_distribution.png','Figure 2. Product browsing duration distributions on a log2(1 + seconds) scale.')
    w=df.groupby('Weekend').Revenue.mean()
    para(f"Weekend and weekday purchase rates were {w[1]:.2%} and {w[0]:.2%}, respectively. The weekend association had Cramer’s V = {q3.estimate:.3f} and Holm p {ptext(q3.p_holm)}. The result {'remained statistically significant' if q3.p_holm<.05 else 'did not meet the corrected significance threshold'} and its magnitude was small. The smallest expected contingency count was {d['min_expected_weekend']:.1f}, supporting the chi-square approximation.")
    para(f"Monthly mean durations differed in the Welch ANOVA (F = {q4.statistic:.3f}; Holm p {ptext(q4.p_holm)}). Descriptive eta squared was {q4.estimate:.3f}. Unequal monthly variances were indicated by the median-centered Levene test (p {ptext(d['monthly_levene_p'])}). The exploratory Kruskal–Wallis test gave H = {d['kruskal_wallis_h']:.2f}, p {ptext(d['kruskal_wallis_p'])}. These omnibus findings do not identify which pairs of months differ. No pairwise month tests were performed.")
    figure('monthly_duration.png','Figure 3. Monthly mean duration with pointwise 95% t intervals; sample sizes differ across months.')
    para(f"The simple linear slope was {q5.estimate:.2f} additional browsing seconds per additional product page (HC3 95% CI {q5.ci_low:.2f} to {q5.ci_high:.2f}; Holm p {ptext(q5.p_holm)}). R-squared was {d['ols_r_squared']:.3f}. Page counts and total browsing time are structurally related, so this association is expected and does not imply that adding pages causes users to stay longer. A log–log sensitivity fit also showed a positive association (slope {d['loglog_slope']:.3f}, unadjusted p {ptext(d['loglog_p'])}).")
    figure('pages_duration.png','Figure 4. Product page counts and duration with the OLS mean fit; the count scale uses log density.')
    para(f"The adjusted logistic model converged with {d['logistic_parameters']} parameters and full design rank. Its joint robust Wald test gave chi-square = {q6.statistic:.2f}, Holm p {ptext(q6.p_holm)}. The largest non-intercept VIF was {d['max_vif_nonintercept']:.2f}. Selected adjusted odds ratios are shown below; all intervals are pointwise. Individual coefficients are exploratory and their Holm adjustment is separate from the six main tests.")
    table(['Predictor / contrast','Adjusted OR','95% CI','Exploratory Holm p'],[[term,f'{c.loc[term,"odds_ratio"]:.3f}',f'{c.loc[term,"ci_low"]:.3f} to {c.loc[term,"ci_high"]:.3f}',ptext(c.loc[term,'p_holm_exploratory'])] for term in ['Log2ProductDuration','ExitRate10pp','Weekend']], 'Table 7. Selected conditional odds associations; all coefficients are available in the output CSV.')
    figure('adjusted_odds.png','Figure 5. Selected logistic odds ratios with pointwise 95% confidence intervals.')
    table(['Question','Statistic','Raw p','Holm p','Decision at 0.05'],[[row.question,f'{row.statistic:.3f}',ptext(row.p_value),ptext(row.p_holm),'Reject H0' if row.reject_holm_05 else 'Do not reject H0'] for row in tests.itertuples()], 'Table 8. Summary of the six primary hypothesis tests.')
    para(f"Assumptions and limitations: residual plots show skewness and nonconstant spread; the Breusch–Pagan diagnostic gave p {ptext(d['breusch_pagan_p'])}. Robust covariance reduces sensitivity of standard errors to heteroscedasticity but does not repair functional-form errors or high leverage. No complete assessment of logit linearity, influence sensitivity, unmeasured confounding, or selection bias was performed. UCI describes sessions from different users, supporting an independence assumption that cannot be verified using source IDs. The source includes ten recorded months and is not a random sample of all shoppers. Measurement within the same session allows reverse direction and temporal ambiguity. Confidence intervals rely on model and sampling assumptions.")
    heading('5. Conclusion')
    para('New visitors purchased more often than returning visitors, and purchased sessions had longer average browsing times. Browsing time also differed across the recorded months. The weekend association was statistically significant but small, showing why a p-value alone is not enough to judge practical importance. These findings describe this dataset. Checking a new group of shoppers would help establish whether the patterns hold elsewhere; a controlled experiment would be needed to support a causal claim.')
    heading('5.1 Lessons Learned',2)
    para('Choosing a test starts with deciding what to compare: a purchase rate, a mean, or an association. This project also shows why assumptions matter. Unequal variances call for Welch tests, skewed browsing times need careful interpretation, and several tests require a multiple-testing correction. A small p-value does not necessarily mean a large or useful difference.')
    heading('5.2 Challenges Faced',2)
    para('Browsing times were strongly skewed, and the groups differed in size and variability. Page counts and duration were closely related, making the adjusted model harder to interpret. Data validation, Welch tests, robust standard errors, and sensitivity checks helped address these issues, although the model assumptions still limit the conclusions.')
    heading('5.3 Future Work',2)
    para('Future work could test nonlinear logit terms with prespecified splines, assess influential sessions, use bootstrap intervals for omnibus effect sizes, validate findings in an independent retailer cohort, and plan adequately powered randomized experiments. If monthly pairwise contrasts are required, specify them and control their multiplicity. A larger engineering platform is unnecessary for the current fixed-data research scope.')
    heading('6. References')
    for ref in [
        '[1] Sakar, C. and Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q. License: CC BY 4.0. Source: '+SOURCE_PAGE,
        '[2] Welch, B. L. (1947). The generalization of Student’s problem when several different population variances are involved. Biometrika, 34, 28–35. https://doi.org/10.1093/biomet/34.1-2.28',
        '[3] Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70.',
        '[4] SciPy documentation. Statistical functions (scipy.stats). https://docs.scipy.org/doc/scipy/reference/stats.html',
        '[5] statsmodels documentation. Statistics and models. https://www.statsmodels.org/stable/index.html',
        '[6] pandas documentation. User guide. https://pandas.pydata.org/docs/user_guide/index.html',
        '[7] Matplotlib documentation. https://matplotlib.org/stable/contents.html']:
        para(ref)
    return sections

def write_report(sections):
    doc=Document()
    sec=doc.sections[0]; sec.top_margin=Inches(.8); sec.bottom_margin=Inches(.8)
    normal=doc.styles['Normal']; normal.font.name='Calibri'; normal.font.size=Pt(11)
    normal.paragraph_format.space_after=Pt(7)
    for name in ['Heading 1','Heading 2','Heading 3']:
        doc.styles[name].font.color.rgb=RGBColor.from_string('174B60')
    doc.add_heading(TITLE,0); doc.add_paragraph(SUBTITLE,style='Subtitle')
    doc.add_paragraph('Formal project report\nDataset: UCI Online Shoppers Purchasing Intention\nScope: inferential statistics course project')
    doc.add_paragraph('Prepared for: ____________________\nPrepared by: ____________________\nSubmission date: ____________________')
    doc.add_page_break(); doc.add_heading('Table of Contents',0)
    field=OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'TOC \\o "1-3" \\h \\z \\u')
    runel=OxmlElement('w:r'); text=OxmlElement('w:t'); text.text='In Word, right-click here and select Update Field to display page numbers.'
    runel.append(text); field.append(runel); doc.add_paragraph()._p.append(field)
    doc.add_page_break()
    footer=sec.footer.paragraphs[0]; footer.alignment=2
    footer.add_run('E-commerce inferential analysis | ')
    pg=OxmlElement('w:fldSimple'); pg.set(qn('w:instr'),'PAGE'); footer._p.append(pg)
    settings=doc.settings.element
    update=OxmlElement('w:updateFields'); update.set(qn('w:val'),'true'); settings.append(update)
    md=[f'# {TITLE}\n\n{SUBTITLE}\n\n## Table of Contents\n']
    web=[f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{TITLE}</title><style>body{{font:16px/1.55 Georgia,serif;max-width:960px;margin:45px auto;padding:0 25px;color:#253340}}h1,h2,h3{{color:#174b60;line-height:1.2}}table{{border-collapse:collapse;width:100%;font:13px/1.4 Arial,sans-serif}}th,td{{border:1px solid #cad5dc;padding:8px;text-align:left}}th{{background:#e9f2f4}}img{{max-width:100%}}figure{{margin:30px 0}}figcaption{{font-size:13px;color:#555}}@media print{{body{{margin:0}}h1{{break-before:page}}table,figure{{break-inside:avoid}}}}</style><h1>{TITLE}</h1><p>{SUBTITLE}</p><h2>Table of Contents</h2><nav><ul>']
    for kind,payload in sections:
        if kind=='heading':
            title,level=payload; anchor=title.split()[0].replace('.','-')
            md.append(f"{'  '*(level-1)}- [{title}](#{anchor})")
            web.append(f'<li><a href="#{anchor}">{html.escape(title)}</a></li>')
    web.append('</ul></nav>')
    for kind,payload in sections:
        if kind=='heading':
            title,level=payload; anchor=title.split()[0].replace('.','-')
            doc.add_heading(title,level); md.append(f'\n<a id="{anchor}"></a>\n\n'+('#'*(level+1))+' '+title+'\n')
            web.append(f'<h{level} id="{anchor}">{html.escape(title)}</h{level}>')
        elif kind=='paragraph':
            doc.add_paragraph(payload); md.append(payload+'\n'); web.append('<p>'+html.escape(payload)+'</p>')
        elif kind=='table':
            headers,rows,caption=payload
            t=doc.add_table(rows=1, cols=len(headers)); t.style='Light Shading Accent 1'
            for cell,value in zip(t.rows[0].cells,headers): cell.text=str(value)
            for row in rows:
                for cell,value in zip(t.add_row().cells,row): cell.text=str(value)
            repeat=OxmlElement('w:tblHeader'); t.rows[0]._tr.get_or_add_trPr().append(repeat)
            for row in t.rows:
                keep=OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(keep)
                for cell in row.cells:
                    for paragraph in cell.paragraphs:
                        for run in paragraph.runs:
                            run.font.size=Pt(9)
            doc.add_paragraph(caption,style='Caption')
            md.extend(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |'])
            md.extend('| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in rows); md.append('\n'+caption+'\n')
            web.append('<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>')
            web.extend('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)
            web.append('</tbody></table><p><em>'+html.escape(caption)+'</em></p>')
        else:
            name,caption=payload
            doc.add_picture(str(ROOT/'outputs/figures'/name),width=Inches(6.1))
            doc.add_paragraph(caption,style='Caption')
            md.append(f'![{caption}](../outputs/figures/{name})\n')
            web.append(f'<figure><img src="../outputs/figures/{name}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>')
    web.append('</html>')
    doc.save(ROOT/'reports/formal_report.docx')
    (ROOT/'reports/formal_report.md').write_text('\n'.join(md),encoding='utf-8')
    (ROOT/'reports/formal_report.html').write_text('\n'.join(web),encoding='utf-8')

def make_slides(df,r):
    prs=Presentation(); prs.slide_width=PInches(13.333); prs.slide_height=PInches(7.5)
    def slide(title,lines,image=None):
        s=prs.slides.add_slide(prs.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=PColor.from_string('F4F7F9')
        band=s.shapes.add_shape(1,0,0,prs.slide_width,PInches(.18)); band.fill.solid(); band.fill.fore_color.rgb=PColor.from_string('087E8B'); band.line.fill.background()
        box=s.shapes.add_textbox(PInches(.65),PInches(.45),PInches(12),PInches(.9))
        p=box.text_frame.paragraphs[0]; p.text=title; p.font.size=PPt(30); p.font.bold=True; p.font.color.rgb=PColor.from_string('174B60')
        x,width=(.7,4.2) if image else (.8,11.5)
        body=s.shapes.add_textbox(PInches(x),PInches(1.65),PInches(width),PInches(4.8)); tf=body.text_frame; tf.word_wrap=True
        for i,line in enumerate(lines):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph(); p.text=line; p.font.size=PPt(20 if image else 24); p.space_after=PPt(20)
        if image: s.shapes.add_picture(str(ROOT/'outputs/figures'/image),PInches(5),PInches(1.7),width=PInches(7.7))
        foot=s.shapes.add_textbox(PInches(.7),PInches(7.05),PInches(12),PInches(.3))
        foot.text_frame.paragraphs[0].text=f'UCI Online Shoppers | Observational associations | {len(prs.slides):02d}'
        foot.text_frame.paragraphs[0].font.size=PPt(11)
        s.notes_slide.notes_text_frame.text='Dataset: Sakar & Kastro (2018), UCI, https://doi.org/10.24432/C5F88Q. Pointwise intervals; main p-values use Holm correction over six tests. See report and notebook for full methods and limitations.'
    t=r['tests']; d=r['diagnostics']
    slide(TITLE,[SUBTITLE,'Research questions, hypothesis testing, confidence intervals, and interpretation','Course project • UCI dataset • Reproducible Python analysis'])
    slide('Research design and dataset',[f'{len(df):,} sessions; {df.Revenue.mean():.2%} ended in purchase.','17 source features plus purchase outcome; ten recorded months.','All sessions retained. Observational design; findings are associations.','Source: Sakar & Kastro (2018), UCI. DOI: 10.24432/C5F88Q.'])
    slide('Six questions, one inferential plan',['Visitor purchase rates; browsing time by purchase outcome.','Weekend association; monthly mean browsing differences.','Pages versus duration; adjusted purchasing associations.','Welch tests, robust regression covariance, Holm adjustment; alpha = 0.05.'])
    slide('Visitor type and purchasing',[f"New minus returning: {100*t.iloc[0].estimate:.2f} percentage points.",f"95% CI: {100*t.iloc[0].ci_low:.2f} to {100*t.iloc[0].ci_high:.2f} pp.",f"Holm p {ptext(t.iloc[0].p_holm)}.",'Unadjusted contrast; investigate journey differences.'],'visitor_rates.png')
    slide('Browsing duration by purchase',[f"Mean difference: {t.iloc[1].estimate/60:.2f} minutes.",f"95% CI: {t.iloc[1].ci_low/60:.2f} to {t.iloc[1].ci_high/60:.2f} minutes.",f"Hedges’ g = {d['hedges_g']:.3f}; Holm p {ptext(t.iloc[1].p_holm)}.",'Skewed durations; groups overlap.'],'duration_distribution.png')
    slide('Weekend and monthly patterns',[f"Weekend: Cramer’s V = {t.iloc[2].estimate:.3f}; Holm p {ptext(t.iloc[2].p_holm)}.",f"Monthly Welch ANOVA: F = {t.iloc[3].statistic:.2f}; Holm p {ptext(t.iloc[3].p_holm)}.",'Monthly omnibus test does not identify differing pairs.'],'monthly_duration.png')
    slide('Pages and product browsing time',[f"OLS slope: {t.iloc[4].estimate:.2f} seconds per page.",f"HC3 95% CI: {t.iloc[4].ci_low:.2f} to {t.iloc[4].ci_high:.2f}.",f"R-squared = {d['ols_r_squared']:.3f}.",'Count and duration are structurally related.'],'pages_duration.png')
    slide('Adjusted purchasing associations',[f"Joint Wald Holm p {ptext(t.iloc[5].p_holm)}.",'Adjusted for duration, exit rate, weekend, visitor type, and month.','Odds ratios describe conditional associations.','Coefficient tests are exploratory.'],'adjusted_odds.png')
    slide('Verification and limitations',['Cross-checks: proportion Z versus chi-square; OLS versus independent least squares.','Clean data round-trip, model convergence, full-rank design, executed notebook.','Selection bias, skewness, influential sessions, and untested logit linearity limit inference.','No causal effects or population-wide generalization established.'])
    slide('Conclusion and next steps',['Interpret effect magnitudes and confidence intervals alongside corrected p-values.','Investigate visitor journeys and exit behavior in a new cohort.','Use a controlled experiment before making causal business claims.','Deliverables: notebook, clean CSV, formal report, figures, and reproducible source.'])
    prs.save(ROOT/'reports/presentation.pptx')

def main():
    print('Running data validation and analysis...',flush=True)
    df,audit,r=run()
    checks=verify_analysis(df,audit,r)
    print('Executing notebook...',flush=True)
    nb=make_notebook()
    codes=[c for c in nb.cells if c.cell_type=='code']
    assert all(c.execution_count is not None for c in codes)
    assert not any(o.output_type=='error' for c in codes for o in c.outputs)
    checks.append({'check':'Notebook executes every code cell without errors and validates schema','passed':True})
    print('Generating formal report and slides...',flush=True)
    write_report(report_sections(df,audit,r,checks)); make_slides(df,r)
    assert len(Document(ROOT/'reports/formal_report.docx').paragraphs)>30
    assert len(Presentation(ROOT/'reports/presentation.pptx').slides)==10
    for filename in ['formal_report.docx','presentation.pptx']:
        with zipfile.ZipFile(ROOT/'reports'/filename) as z: assert z.testzip() is None
    checks.append({'check':'Generated Word and 10-slide PowerPoint reopen and pass archive integrity checks','passed':True})
    (ROOT/'outputs/verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    packages=['pandas','numpy','scipy','statsmodels','matplotlib','seaborn','nbformat','nbclient','ipykernel','python-docx','python-pptx']
    versions={p:importlib.metadata.version(p) for p in packages}
    (ROOT/'outputs/environment.json').write_text(json.dumps({'python':sys.version,'packages':versions},indent=2),encoding='utf-8')
    (ROOT/'requirements-lock.txt').write_text('\n'.join(f'{p}=={v}' for p,v in versions.items())+'\n',encoding='utf-8')
    print(f'Complete: {len(checks)} verification checks passed. Project: {ROOT}',flush=True)

if __name__=='__main__': main()
