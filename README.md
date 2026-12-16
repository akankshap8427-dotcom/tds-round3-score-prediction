# Round 3 Score Prediction

This project estimates Round 3, Round 4, and Round 5 scores from Round 1 and Round 2. The Streamlit app also shows model evaluation results, a score trend chart, and a separate what-if calculator.

## Project files

- `app.py` runs the Streamlit app.
- `round3_models.joblib` contains the trained models and evaluation results used by the app. The app can load it from the repository root or from a `models` folder.
- `round3_steps_1_to_6.ipynb` shows the data preparation, model comparisons, predictions, and model export steps.
- `requirements.txt` lists the Python packages needed to run the app.
- `student_profile.json` provides the starting name and R1/R2 values for the app's editable profile fields.

## Data and limitations

The score sheet is used to look up the entered student's Round 1 and Round 2 scores. Model training and evaluation use synthetic labelled data, not actual future student results. The reported metrics describe performance on held-out synthetic profiles; they do not guarantee accuracy on real scores.

The app calculates the final average as the equal-weight mean of all five rounds. Confirm that this matches the society's scoring rule.

## Run locally

1. Keep the two CSV files used by the notebook in your Downloads folder. The real score sheet contains other students' scores, so do not add it to this public repository.
2. Open this notebook from the project folder in Jupyter and run its cells. It reads your R1/R2 from the score sheet and writes the model bundle to `models/round3_models.joblib` and your profile to `student_profile.json` in the notebook's working folder.
3. In a terminal opened in the folder containing `app.py`, install the packages with `python -m pip install -r requirements.txt`.
4. Run `streamlit run app.py`.

## Deployed app and profile data

The app is deployed on Streamlit Community Cloud from this GitHub repository. The profile fields are editable, so visitors can enter another name and R1/R2 scores and get that person's estimates.

Because this repository is public, `student_profile.json` and the name and scores inside it are also public. Keep it in the repository only if you are comfortable sharing those values. If you remove it, the app still runs, but it starts with the default name `Student` and scores of 0 and 0 unless profile values are configured in Streamlit Secrets.

