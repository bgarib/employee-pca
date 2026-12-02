# Employee PCA: 12 columns to 2 named components

Principal Component Analysis on an HR dataset of 474 employees. The first pass kept only 60% of the variance with 2 components and left 7 of 12 variables almost unrepresented. After diagnosing why and cleaning the input, **2 components keep 86.4% of the variance** and each has a clear business meaning.

| | Baseline | Refined |
|---|---|---|
| Input | 12 columns (7 numeric, 5 one-hot dummies) | 5 numeric variables, 1 outlier removed |
| Variance kept with 2 components | 60.1% | **86.4%** |
| Components needed for 80% | 4 | **2** |
| Variables with communality < 0.05 | 7 of 12 | 0 of 5 |

## The two components

After varimax rotation every variable loads on one component only:

| Variable | Pay & Education | Experience & Age |
|---|---|---|
| Starting salary | 0.61 | |
| Current salary | 0.60 | |
| Years of education | 0.51 | |
| Previous experience | | 0.70 |
| Age | | 0.69 |

![Component loadings](images/component_plot.png)

## What I did and why

1. **Standardized everything.** Salary has a std of about 17,000; education about 3. Unscaled, PC1 would just be salary.
2. **Baseline PCA on all 12 columns.** Eigenvalues 2.89, 1.86, 1.04, 0.93. Kaiser's rule says 3 components, the 80% rule says 4. The last 2 components explain 0% because complete dummy sets (gender_f + gender_m = 1) are perfectly collinear.
3. **Read the communalities.** Job tenure (0.005), minority (0.04), gender (0.03) and job category (0.04 or less) were barely captured. Each dummy group was dropped as a whole.
4. **Removed one outlier.** Employee 28, a manager earning 135,000 (starting salary 79,980), sat far from everyone else on PC1.
5. **Refit and rotated.** 5 variables, 2 components, 86.4% of the variance. Varimax made the structure clean: no variable loads above 0.25 on both.

**Trade-off:** gender, minority, job category and tenure leave the PCA. If a later model needs them (for example a pay-gap analysis), they go back in as separate features next to the two components rather than forced into them.

## Files

- [`pca_employee.py`](pca_employee.py): the full analysis as one reproducible script
- [`pca_employee.ipynb`](pca_employee.ipynb): the original notebook with charts and written answers

```bash
pip install -r requirements.txt
python pca_employee.py path/to/Employee_data.xlsx
```

The dataset is IE course material and is not included.

IE Business School, Master in Business Analytics and Data Science, Machine Learning I, November 2026.

**Stack:** Python, pandas, scikit-learn, factor_analyzer, matplotlib, seaborn
