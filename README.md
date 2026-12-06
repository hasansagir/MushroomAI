# MushroomAI | FEE308 Data Mining

## Research question
Can observable physical and environmental features predict the edible or poisonous/unknown label in a simulated mushroom dataset?

This is an educational classification experiment, not a real-world mushroom consumption safety system.

## Dataset and attribution
D. Wagner, D. Heider and G. Hattab, *Secondary Mushroom*, UCI Machine Learning Repository, DOI: [10.24432/C5FP5Q](https://doi.org/10.24432/C5FP5Q). License: CC BY 4.0. Source: https://archive.ics.uci.edu/dataset/848/secondary+mushroom+dataset . Related paper: https://doi.org/10.1038/s41598-021-87602 .

1. Download the archive using the UCI Download button.
2. Extract the original `secondary_data.csv` (semicolon-separated) into the same directory as the notebook and `main.py`. Do not open and resave it in a spreadsheet or shuffle the rows.
3. The raw CSV is not bundled here; the original data can be obtained using the above instructions.

## Reproduce the results
Google Colab: open the `.ipynb` notebook, run the first code cell and select the CSV when prompted. Run the remaining cells in order. Save the notebook after execution. Colab session files are temporary.

Local Python (if authorized on the machine): from the project directory, run `python -m pip install -r requirements.txt` and `python main.py`. The script saves the figures and CSV tables into the working directory. The notebook and script use the same analysis. The package was assembled from the recorded Colab run and the script was syntax-checked; it has not been independently rerun on the dataset. The recorded environment was Python 3.13.18, pandas 2.2.3, NumPy 2.4.6, scikit-learn 1.6.1; matplotlib and seaborn versions were not recorded.

## Methods and limitations
- 61,069 records, 20 predictors and one target (`e`=0, `p`=1).
- 173 provisional groups inferred from the original row order (353 records per block); group identity is not independently verified.
- 138 training groups and 35 held-out groups; stratified group-aware five-fold CV, seed 42. Fold-local imputation, scaling and encoding.
- Majority-class baseline, logistic regression and decision tree. Hyperparameters and F2 thresholds selected on training folds; the test set was not used for tuning. The low F2 thresholds resulted in all-positive predictions in the recorded evaluation.
- Recorded held-out average precision: baseline 54.29%, logistic regression 75.21%, decision tree 59.90%. The AP target of 85% was not reached.
- Results reflect simulated samples and provisional groups, not field safety. Code and report drafting were AI-assisted (ChatGPT); verify and disclose use under course rules. Scikit-learn reference: https://www.jmlr.org/papers/v12/pedregosa11a.html .

## Files
- Numbered notebook: recorded code and outputs (cleaned duplicate and empty cells, removed Colab export helpers).
- `main.py`: standalone analysis script; `requirements.txt`: recorded package versions where available.
- `results/`: original exported figures, CSV tables and environment details.
- Final report PDF and presentation MP4: to be added after completing the video and confirming the submission details. Both repository and YouTube links belong on the report cover.
