import pandas as pd
import ast

df = pd.read_csv("MIMIC-IV-Ext-Specialty-prediction.csv")
specialty_map = {
    # --- ENT / Otorhinolaryngology ---
    "ent": "Otorhinolaryngology",
    "otolaryngology": "Otorhinolaryngology",
    "otorhinolaryngologist": "Otorhinolaryngology",
    "ear nose throat": "Otorhinolaryngology",
    # --- Oncology ---
    "oncologist": "Oncology",
    "surgical oncology": "Oncology",
    "medical oncology": "Oncology",
    "cancer specialist": "Oncology",
    # --- Surgery (General) ---
    "general surgery": "General Surgery",
    "surgeon": "General Surgery",
    "trauma surgery": "General Surgery",
    "colorectal surgery": "General Surgery",
    "bariatric surgery": "General Surgery",
    # --- Cardiothoracic / Cardiac Surgery ---
    "cardiac surgery": "Cardiothoracic Surgery",
    "thoracic surgery": "Cardiothoracic Surgery",
    # --- Cardiology ---
    "cardiologist": "Cardiology",
    "cardiac electrophysiology": "Cardiology",
    # --- Gastroenterology ---
    "gastroenterology": "Gastroenterology",
    "gi": "Gastroenterology",
    "hepatology": "Gastroenterology",
    # --- OB/GYN ---
    "obgyn": "Obstetrics and Gynecology",
    "ob/gyn": "Obstetrics and Gynecology",
    "gynecology": "Obstetrics and Gynecology",
    "obstetrics": "Obstetrics and Gynecology",
    # --- Internal Medicine ---
    "internal medicine": "Internal Medicine",
    "internal med": "Internal Medicine",
    "im": "Internal Medicine",
    "general medicine": "Internal Medicine",
    "primary care / internal medicine": "Internal Medicine",
    # --- Family Medicine / Primary Care ---
    "primary care": "Family Medicine",
    "general practice": "Family Medicine",
    # --- Psychiatry / Mental Health ---
    "psychiatry": "Psychiatry",
    "psych": "Psychiatry",
    "mental health": "Psychiatry",
    # --- Dermatology ---
    "dermatology": "Dermatology",
    "derm": "Dermatology",
    # --- Neurology ---
    "neurology": "Neurology",
    "stroke medicine": "Neurology",
    # --- Neurosurgery ---
    "neurosurgery": "Neurosurgery",
    # --- Emergency ---
    "emergency medicine": "Emergency Medicine",
    "er": "Emergency Medicine",
    "ed": "Emergency Medicine",
    # --- Orthopedics / Orthopedic Surgery ---
    "orthopedics": "Orthopedic Surgery",
    "orthopedic surgery": "Orthopedic Surgery",
    "ortho": "Orthopedic Surgery",
    "orthopaedics": "Orthopedic Surgery",
    "hand surgery": "Orthopedic Surgery",
    # --- Pulmonology ---
    "pulmonology": "Pulmonology",
    "pulmonary medicine": "Pulmonology",
    "intensive care medicine": "Pulmonology",  # Can also go to Critical Care
    # --- Critical Care ---
    "critical care medicine": "Critical Care",
    "intensive care": "Critical Care",
    # --- Nephrology / Renal ---
    "nephrology": "Nephrology",
    "renal medicine": "Nephrology",
    # --- Endocrinology ---
    "endocrinology": "Endocrinology",
    # --- Rheumatology ---
    "rheumatology": "Rheumatology",
    "rheum": "Rheumatology",
    # --- Hematology ---
    "hematology": "Hematology",
    # --- Infectious Disease ---
    "infectious disease": "Infectious Disease",
    # --- Geriatrics ---
    "geriatrics": "Geriatrics",
    "geriatric medicine": "Geriatrics",
    # --- Addiction Medicine ---
    "addiction medicine": "Addiction Medicine",
    # --- Pain Medicine ---
    "pain management": "Pain Medicine",
    "pain medicine": "Pain Medicine",
    # --- Podiatry ---
    "podiatry": "Podiatry",
    "podiatric surgery": "Podiatry",
    # --- Oral & Maxillofacial Surgery ---
    "oral surgery": "Oral and Maxillofacial Surgery",
    "oral and maxillofacial surgery": "Oral and Maxillofacial Surgery",
    "maxillofacial surgery": "Oral and Maxillofacial Surgery",
    # --- Wound Care ---
    "wound care specialist": "Wound Care",
    "wound care": "Wound Care",
    # --- Physical Medicine ---
    "physical medicine and rehabilitation": "Physical Medicine and Rehabilitation",
}

specialty_map_in = {
    "ear": "Otorhinolaryngology",
    "nose": "Otorhinolaryngology",
    "throat": "Otorhinolaryngology",
    "cancer": "Oncology",
    "tumor": "Oncology",
    "trauma": "General Surgery",
    "colorectal": "General Surgery",
    "bariatric": "General Surgery",
    "electrophysiology": "Cardiology",
    "stroke": "Neurology",
    "foot": "Podiatry",
    "podiatric": "Podiatry",
    "maxillofacial": "Oral and Maxillofacial Surgery",
    "wound": "Wound Care",
    "geriatr": "Geriatrics",
    "rheumat": "Rheumatology",
    "renal": "Nephrology",
    "lung": "Pulmonology",
    "kidney": "Nephrology",
    "pain": "Pain Medicine",
}


def normalize(specialties):
    specialties = specialties.replace("&", "and")
    specialties = ast.literal_eval(specialties)
    specialties = [specialty.strip() for specialty in specialties]
    for i, specialty in enumerate(specialties):
        if specialty.lower() in specialty_map.keys():
            specialties[i] = specialty_map[specialty.lower()]
            continue
        for key in specialty_map_in.keys():
            if key in specialty.lower():
                specialties[i] = specialty_map_in[key]
    return specialties


def evaluate_strict_specialty(groundtruths, predictions):
    groundtruths = set(
        [
            groundtruth.lower()
            for groundtruth in groundtruths
            if groundtruth != "NO ANSWER"
        ]
    )
    if len(groundtruths) == 0 or len(predictions) == 0:
        return float("nan")
    correct = min(
        [prediction.lower() in groundtruths for prediction in predictions].count(True),
        len(groundtruths),
    )
    return correct / min(len(predictions), len(groundtruths))


def evaluate_overlap_specialty(groundtruths, predictions):
    return len(set(groundtruths) & set(predictions)) != 0


df["normalized_specialty_Qwen3_4B_General"] = df.apply(
    lambda x: normalize(x["specialty_Qwen3_4B_General"]), axis=1
)
df["normalized_specialty_Qwen3_4B_Clinical"] = df.apply(
    lambda x: normalize(x["specialty_Qwen3_4B_Clinical"]), axis=1
)
df["normalized_specialty_primary_diagnosis"] = df.apply(
    lambda x: normalize(x["specialty_primary_diagnosis"]), axis=1
)


df["eval_strict_Qwen3_4B_General"] = df.apply(
    lambda x: evaluate_strict_specialty(
        x["normalized_specialty_primary_diagnosis"],
        x["normalized_specialty_Qwen3_4B_General"],
    ),
    axis=1,
)
df["eval_strict_Qwen3_4B_Clinical"] = df.apply(
    lambda x: evaluate_strict_specialty(
        x["normalized_specialty_primary_diagnosis"],
        x["normalized_specialty_Qwen3_4B_Clinical"],
    ),
    axis=1,
)
df["eval_overlap_Qwen3_4B_General"] = df.apply(
    lambda x: evaluate_overlap_specialty(
        x["normalized_specialty_primary_diagnosis"],
        x["normalized_specialty_Qwen3_4B_General"],
    ),
    axis=1,
)
df["eval_overlap_Qwen3_4B_Clinical"] = df.apply(
    lambda x: evaluate_overlap_specialty(
        x["normalized_specialty_primary_diagnosis"],
        x["normalized_specialty_Qwen3_4B_Clinical"],
    ),
    axis=1,
)

df.to_csv("MIMIC-IV-Ext-Specialty-evaluation.csv", index=False)

df = df.dropna(subset=["eval_strict_Qwen3_4B_General", "eval_strict_Qwen3_4B_Clinical"])

accuracy_strict_General = df["eval_strict_Qwen3_4B_General"].mean()
accuracy_strict_Clinical = df["eval_strict_Qwen3_4B_Clinical"].mean()
accuracy_overlap_General = df["eval_overlap_Qwen3_4B_General"].mean()
accuracy_overlap_Clinical = df["eval_overlap_Qwen3_4B_Clinical"].mean()

with open("specialty-results.txt", "w") as f:
    f.write("Specialty Evaluation Results\n")
    f.write(f"Strict Accuracy Qwen3-4B General: {accuracy_strict_General:.4f}\n")
    f.write(f"Strict Accuracy Qwen3-4B Clinical: {accuracy_strict_Clinical:.4f}\n")
    f.write(f"Overlap Accuracy Qwen3-4B General: {accuracy_overlap_General:.4f}\n")
    f.write(f"Overlap Accuracy Qwen3-4B Clinical: {accuracy_overlap_Clinical:.4f}\n")
