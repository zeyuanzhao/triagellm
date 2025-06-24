# LLM Benchmark for Clinical-Decision Support using Qwen3-4B
This repository is based on [BIMSBbioinfo/medLLMbenchmark](https://github.com/BIMSBbioinfo/medLLMbenchmark). This fork replaces the Claude models with a locally-ran Qwen3-4B model. The code in this repository is used to created the curated dataset from the original MIMIC-IV-ED, MIMIC-IV and MIMIC-IV-Note datasets.

## Installation
1. Clone this repository

2. Download the following datasets:\
MIMIC-IV-ED: https://physionet.org/content/mimic-iv-ed/2.2/ \
MIMIC-IV: https://physionet.org/content/mimiciv/3.0/ \
MIMIC-IV-Note: https://physionet.org/content/mimic-iv-note/2.2/

3. Place all three datasets in a folder named `data` in the root directory of this repository

## Running
Change the model settings as needed in `functions/LLM.py` or in each of the python files to run efficiently on your setup.

Run the following python files to set up the dataset:\
```MIMIC-IV-Ext-Creation.py```\
```create_ground_truth_specialty.py```

Run the following python files in any order to generate predictions:\
```Qwen_diag_ClinicalUser.py```\
```Qwen_diag_GeneralUser.py```\
```Qwen_spec_ClinicalUser.py```\
```Qwen_spec_GeneralUser.py```\
```Qwen_triage_ClinicalUser.py```\
```Qwen_triage_GeneralUser.py```

Run the following python files after generating predictions to clean up:\
```postprocess_specialty_prediction.py```\
```postprocess_diagnosis_prediction.py```\
```postprocess_triage_prediction.py```

## Results
The final triage, specialty, and diagnosis predictions for both general and clinical user are located in:\
```MIMIC-IV-Ext-Triage-prediction.csv```\
```MIMIC-IV-Ext-Specialty-prediction.csv```\
```MIMIC-IV-Ext-Diagnosis-prediction.csv```