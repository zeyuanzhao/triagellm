from datasets import load_dataset

dataset = load_dataset("ncbi/pubmed", name="2024", streaming=True, split="train")