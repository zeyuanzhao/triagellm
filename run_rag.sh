nohup python Qwen_triage_ClinicalUser.py --rag > Qwen_triage_ClinicalUser.log 2>&1 &
nohup python Qwen_triage_GeneralUser.py --rag > Qwen_triage_GeneralUser.log 2>&1 &
nohup python Qwen_specialty_ClinicalUser.py --rag > Qwen_specialty_ClinicalUser.log 2>&1 &
nohup python Qwen_specialty_GeneralUser.py --rag > Qwen_specialty_GeneralUser.log 2>&1 &
nohup python Qwen_diagnosis_ClinicalUser.py --rag > Qwen_diagnosis_ClinicalUser.log 2>&1 &
nohup python Qwen_diagnosis_GeneralUser.py --rag > Qwen_diagnosis_GeneralUser.log 2>&1 &