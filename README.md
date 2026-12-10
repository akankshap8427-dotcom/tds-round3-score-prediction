# Round 3 prediction app

## Files
- `round3_steps_1_to_6.ipynb`: data preparation, training, evaluation, predictions, trend chart, what-if arithmetic, and model export.
- `app.py`: Streamlit dashboard. It reads the exported model bundle and displays predictions, metrics, charts, and the separate what-if simulator.
- `requirements.txt`: Python packages.

## Run locally
1. Create and activate a Python virtual environment in this folder, then install packages with `python -m pip install -r requirements.txt`.
2. Open and run every cell in the notebook. In Colab, upload the real score CSV and the synthetic labelled CSV when prompted. The notebook saves `models/round3_models.joblib` and `student_profile.json` to its current working folder.
3. Keep the app and generated `models` folder together. For a local run, keep `student_profile.json` beside `app.py`.
4. Run `streamlit run app.py` from this folder.

## Deployment preparation
The code is ready to connect to a hosting service, but has not been published. Do not add the real score CSV or `student_profile.json` to a public repository. If publishing with the student's personal values, configure Streamlit secrets `student_name`, `round_1_score`, and `round_2_score` in the hosting dashboard. The deployed page may make those values visible to its audience. Enter the AI benchmark in the app only if the society gives it to you.
