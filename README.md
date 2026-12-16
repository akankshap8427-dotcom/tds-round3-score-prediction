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

The app calculates the final average as the arithmetic mean of the five round scores.

## Local setup

The notebook reads `ML-Points-TDS-26.csv` and `TDS_Round3_Discrete_Synthetic_Labelled_Dataset gpt.csv` from the Downloads folder. The score sheet supplies the student's Round 1 and Round 2 scores; model training and evaluation use the synthetic file. The real score sheet contains other students' results and is not included in this public repository.

When the notebook runs from the project folder in Jupyter, it saves the trained model bundle under `models/round3_models.joblib` and the profile defaults in `student_profile.json` beside the notebook. The app uses the packages listed in `requirements.txt`; they are installed from the project folder with `python -m pip install -r requirements.txt`. The local app starts from that folder with `streamlit run app.py`.

## Deployed app and profile data

The app is deployed on Streamlit Community Cloud from this GitHub repository. The profile fields are editable, so visitors can enter another name and R1/R2 scores and get that person's estimates.

Because this repository is public, `student_profile.json` and the name and scores inside it are also publicly accessible. Removing the file does not stop the app; without profile values in Streamlit Secrets, it starts with the default name `Student` and scores of 0 and 0.

