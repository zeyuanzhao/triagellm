# PREDICT TRIAGE/ACUITY CLINICAL USER CASE

# Import libraries
import pandas as pd
from functions.LLM import generate_responses, separate_thinking

# Settings
DEVICE_MAP = {"": "cuda:1"}

# Load Data from create_ground_truth_specialty.py
df = pd.read_csv("MIMIC-IV-Ext-Triage.csv")

# DEBUG: Run on subset
# df = df.head(100)

# Create system and user prompts
system_prompt = """You are a nurse with emergency and triage experience. You have expertise in determining the most appropriate triage level using the patient's history of present illness, personal information and initial vitals. 
You will assign a triage level based on the Emergency Severity Index (ESI), which ranges from ESI level 1 (highest acuity) to ESI level 5 (lowest acuity):
1: Assign if the patient requires immediate lifesaving intervention.
2: Assign if the patient is in a high-risk situation (e.g., confused, lethargic, disoriented, or experiencing severe pain/distress).
3: Assign if the patient requires two or more diagnostic or therapeutic interventions and their vital signs are within acceptable limits for non-urgent care.
4: Assign if the patient requires one diagnostic or therapeutic intervention (e.g., lab test, imaging, or EKG).
5: Assign if the patient does not require any diagnostic or therapeutic interventions beyond a physical exam (e.g., no labs, imaging, or wound care).

Task: Determine the triage level

Instructions:
1. Analyze the patient's history of present illness, personal information, and initial vitals carefully.
2. Identify the most appropriate triage level based on the provided information.
3. Respond with the triage level in an <acuity> tag.
4. Respond only with a number from 1 to 5 inside the tag, corresponding to the ESI levels.
5. There should be only one <acuity> tag in the response.

Example response:
<acuity>[integer 1-5]</acuity>
"""
user_prompt = """History of present illness: 
{hpi}
====
Personal information: 
{patient_info}.
====
Initial vitals:
{initial_vitals}."""
messages = df.apply(
    lambda x: [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": user_prompt.format(
                hpi=x["HPI"],
                patient_info=x["patient_info"],
                initial_vitals=x["initial_vitals"],
            ),
        },
    ],
    axis=1,
).to_list()

# Generate responses and separate thinking from output
results = generate_responses(messages, model="Qwen/Qwen3-4B", device_map=DEVICE_MAP)
thinking_contents, output_contents = separate_thinking(results)

# Save results to a csv file
df["triage_Qwen3_4B"] = output_contents

# Save thinking and responses to a csv file
thinking_df = pd.DataFrame(
    {
        "stay_id": df["stay_id"],
        "thinking_Qwen3_4B": thinking_contents,
        "response_Qwen3_4B": output_contents,
    }
)

df.to_csv("MIMIC-IV-Ext-Triage-Clinical.csv", index=False)
thinking_df.to_csv("MIMIC-IV-Ext-Triage-Clinical-Thinking.csv", index=False)
