"""Human-readable names and category labels for the web UI / API."""

DATASET_INFO = {
    "cleveland": dict(name="UCI Cleveland", outcome="Current coronary artery disease (angiography)",
                      note="303 patients from the Cleveland Clinic."),
    "framingham": dict(name="Framingham", outcome="10-year incident coronary heart disease",
                       note="4,240 participants of the Framingham Heart Study."),
    "brfss": dict(name="CDC BRFSS", outcome="Self-reported coronary heart disease / heart attack",
                  note="253,680 responses to the 2015 CDC BRFSS survey."),
    "synthetic": dict(name="Synthetic (test only)", outcome="Simulated label",
                      note="Generated data for checking the software. Not real patients."),
}

FEATURE_LABELS = {
    # Cleveland
    "age": "Age (years)", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure (mmHg)",
    "chol": "Serum cholesterol (mg/dL)", "fbs": "Fasting blood sugar > 120 mg/dL",
    "restecg": "Resting ECG", "thalach": "Maximum heart rate (bpm)", "exang": "Exercise-induced angina",
    "oldpeak": "ST depression (exercise vs rest)", "slope": "Slope of peak-exercise ST segment",
    "ca": "Major vessels coloured by fluoroscopy (0-3)", "thal": "Thalassemia test",
    # Framingham
    "male": "Sex", "education": "Education level (1-4)", "currentSmoker": "Current smoker",
    "cigsPerDay": "Cigarettes per day", "BPMeds": "On blood-pressure medication",
    "prevalentStroke": "History of stroke", "prevalentHyp": "Hypertension",
    "diabetes": "Diabetes", "totChol": "Total cholesterol (mg/dL)", "sysBP": "Systolic BP (mmHg)",
    "diaBP": "Diastolic BP (mmHg)", "BMI": "Body-mass index", "heartRate": "Resting heart rate (bpm)",
    "glucose": "Glucose (mg/dL)", "pulse_pressure": "Pulse pressure (sysBP - diaBP)",
    # BRFSS
    "HighBP": "High blood pressure", "HighChol": "High cholesterol", "CholCheck": "Cholesterol checked in 5 yrs",
    "Smoker": "Smoked >= 100 cigarettes", "Stroke": "Ever had a stroke", "PhysActivity": "Physical activity (30 days)",
    "Fruits": "Eats fruit daily", "Veggies": "Eats vegetables daily", "HvyAlcoholConsump": "Heavy alcohol use",
    "AnyHealthcare": "Has health coverage", "NoDocbcCost": "Skipped doctor due to cost",
    "GenHlth": "General health (1 excellent - 5 poor)", "MentHlth": "Poor mental-health days (0-30)",
    "PhysHlth": "Poor physical-health days (0-30)", "DiffWalk": "Difficulty walking", "Sex": "Sex",
    "Age": "Age band (1 = 18-24 ... 13 = 80+)", "Education": "Education (1-6)", "Income": "Income (1-8)",
    "Diabetes": "Diabetes status",
}

_YN = {0: "No", 1: "Yes"}
CATEGORY_LABELS = {
    "sex": {0: "Female", 1: "Male"}, "male": {0: "Female", 1: "Male"}, "Sex": {0: "Female", 1: "Male"},
    "cp": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic"},
    "restecg": {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"},
    "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
    "Diabetes": {0: "No diabetes", 1: "Pre-diabetes", 2: "Diabetes"},
}


def category_label(col, value):
    v = int(value) if float(value).is_integer() else value
    return CATEGORY_LABELS.get(col, _YN).get(v, str(v))


def feature_label(col):
    return FEATURE_LABELS.get(col, col)


def describe_schema(meta, numeric_info, categorical_values, defaults):
    """Form schema for the frontend, in the model's feature order."""
    out = []
    for c in list(meta["numeric"]) + list(meta["categorical"]):
        if c in meta["numeric"]:
            lo, hi, med = numeric_info[c]
            out.append(dict(name=c, label=feature_label(c), type="number", min=lo, max=hi,
                            default=defaults.get(c, med)))
        else:
            vals = categorical_values[c]
            out.append(dict(name=c, label=feature_label(c), type="select",
                            options=[dict(value=v, label=category_label(c, v)) for v in vals],
                            default=defaults.get(c, vals[0])))
    return out
