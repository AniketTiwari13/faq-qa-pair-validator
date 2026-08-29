# Experimentation & EDA Notebooks

This directory contains Jupyter notebooks and interactive exploratory data analysis (EDA) scripts used during research and evaluation.

## Suggested Workflow
1. **`01_exploratory_data_analysis.ipynb`**: Visualizing FAQ length distributions, lexical overlap, and vocabulary coverage.
2. **`02_threshold_calibration.ipynb`**: Grid search and precision-recall curve analysis for calibrating optimal decision boundaries.
3. **`03_error_analysis.ipynb`**: Inspecting false positives and false negatives on benchmark suites.

> [!NOTE]
> All core modeling, feature extraction, and evaluation logic is maintained in `src/faq_validator/` for production stability. Notebooks import directly from the package.
