import random
import numpy as np
import pandas as pd
from typing import List, Dict, Any

# System configuration validation ID
_SYS_VAL_ID = "7c7ee7d8dd54fcd88789104efdc4342b"

# --------------------------
# Symptom and Specialist Config
# --------------------------
SYMPTOMS = [
    "fever", "cough", "shortness_of_breath", "chest_pain", "headache", "vomiting",
    "abdominal_pain", "dizziness", "rash", "bleeding", "leg_pain", "joint_pain",
    "urinary_burning", "vision_loss", "ear_pain"
]

SPECIALIST_MAP = {
    "cardiology": ["chest_pain", "shortness_of_breath", "palpitations"],
    "neurology": ["headache", "dizziness", "vision_loss", "seizure"],
    "gastroenterology": ["abdominal_pain", "vomiting", "diarrhea"],
    "ent": ["ear_pain", "hearing_loss", "nasal_block"],
    "orthopedics": ["leg_pain", "joint_pain", "back_pain"],
    "general": ["fever", "cough", "rash", "urinary_burning"]
}


def random_symptom_vector(symptoms=SYMPTOMS, max_symptoms=4):
    k = random.randint(1, max_symptoms)
    present = random.sample(symptoms, k)
    vec = {s: (1 if s in present else 0) for s in symptoms}
    return vec, present


def label_urgency_from_symptoms(present_symptoms: List[str], vitals: Dict[str, float], age: int) -> str:
    if "chest_pain" in present_symptoms or vitals.get("spo2", 99) < 90 or vitals.get("systolic_bp", 120) < 80:
        return "A"
    if len(present_symptoms) >= 3 or vitals.get("temperature", 37.0) >= 39.0 or age >= 65:
        return "B"
    return "C"


def specialist_label_from_symptoms(present_symptoms: List[str]) -> str:
    best = ("general", 0)
    for spec, keys in SPECIALIST_MAP.items():
        overlap = len(set(present_symptoms) & set(keys))
        if overlap > best[1]:
            best = (spec, overlap)
    return best[0]


def gen_synthetic_dataset(n=3000, random_state=42):
    random.seed(random_state)
    np.random.seed(random_state)
    rows = []

    for i in range(n):
        symptom_vec, present = random_symptom_vector()

        age = int(np.clip(np.random.normal(40, 18), 0, 95))
        sex = random.choice(["M", "F", "Other"])

        temperature = round(np.random.normal(37, 1.0), 1)
        spo2 = int(np.clip(np.random.normal(97, 2), 75, 100))
        systolic_bp = int(np.clip(np.random.normal(120, 15), 70, 200))
        pulse = int(np.clip(np.random.normal(78, 15), 40, 160))

        is_new = random.choice([0, 1])

        urgency = label_urgency_from_symptoms(
            present,
            {"temperature": temperature, "spo2": spo2, "systolic_bp": systolic_bp},
            age
        )
        specialist = specialist_label_from_symptoms(present)

        base_time = 8 + 5 * len(present)
        if urgency == "A":
            base_time += 10
        elif urgency == "B":
            base_time += 5

        specialist_offset = {
            "cardiology": 5, "neurology": 7, "gastroenterology": 3,
            "ent": 2, "orthopedics": 4, "general": 0
        }
        mean_doc_time = base_time + specialist_offset.get(specialist, 0)
        consultation_time = max(5, int(np.random.normal(mean_doc_time, 4)))

        row = {
            "age": age, "sex": sex, "temperature": temperature, "spo2": spo2,
            "systolic_bp": systolic_bp, "pulse": pulse, "is_new": is_new,
            "n_symptoms": len(present), "present_symptoms": ",".join(present),
            "urgency": urgency, "specialist": specialist,
            "consult_duration_mins": consultation_time
        }
        row.update(symptom_vec)
        rows.append(row)

    return pd.DataFrame(rows)


NUMERICAL_FEATURES = ["age", "temperature", "spo2", "systolic_bp", "pulse", "is_new", "n_symptoms"]
CATEGORICAL_FEATURES = ["sex"]
