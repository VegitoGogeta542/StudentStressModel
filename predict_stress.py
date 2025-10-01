import joblib
import pandas as pd

# Load trained model
model = joblib.load("random_forest_model.joblib")

# Features and their expected ranges
features_with_ranges = {
    "anxiety_level": "0 – 21",
    "self_esteem": "0 – 30",
    "mental_health_history": "0 or 1",
    "depression": "0 – 27",
    "headache": "0 – 5",
    "blood_pressure": "1 – 3",
    "sleep_quality": "0 – 5",
    "breathing_problem": "0 – 5",
    "noise_level": "0 – 5",
    "living_conditions": "0 – 5",
    "safety": "0 – 5",
    "basic_needs": "0 – 5",
    "academic_performance": "0 – 5",
    "study_load": "0 – 5",
    "teacher_student_relationship": "0 – 5",
    "future_career_concerns": "0 – 5",
    "social_support": "0 – 5",
    "peer_pressure": "0 – 5",
    "extracurricular_activities": "0 – 5",
    "bullying": "0 – 5"
}

user_data = []
print("\nPlease enter the following information (use numeric values within the given ranges):\n")
for feature, rng in features_with_ranges.items():
    value = float(input(f"{feature} (range {rng}): "))
    user_data.append(value)

X_new = pd.DataFrame([user_data], columns=features_with_ranges.keys())

prediction = model.predict(X_new)[0]

if prediction == 0:
    prediction = "Low Stress"
elif prediction == 1:
    prediction = "Moderate Stress"
else:
    prediction = "High Stress"

print(f"\nPredicted Stress Level: {prediction}")