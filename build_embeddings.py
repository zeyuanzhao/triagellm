from dotenv import load_dotenv

load_dotenv()

import os
import pandas as pd
import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from datasets import load_dataset, IterableDataset
from sentence_transformers import SentenceTransformer
from chromadb.utils.embedding_functions import EmbeddingFunction

N_SAMPLES = 5000000
BATCH_SIZE = 32
DEVICE = ["cuda:0"]
EMBEDDING_MODEL = "abhinand/MedEmbed-small-v0.1"


class SentenceTransformerEF(EmbeddingFunction):
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def __call__(self, texts):
        return self.model.encode(
            texts, convert_to_numpy=True, batch_size=64, device=DEVICE  # type: ignore
        )


client = chromadb.PersistentClient(path="rag_data/chroma_db")
ef = SentenceTransformerEF()

collection = client.get_or_create_collection(
    name="rag", embedding_function=ef  # type: ignore[arg-type]
)


dataset = load_dataset("z1az/pubmed", streaming=True, split="train")
batched_dataset = dataset.batch(batch_size=BATCH_SIZE)  # type: ignore


def unpack(batch):
    return [dict(zip(batch.keys(), values)) for values in zip(*batch.values())]


total_samples = 0
for packed_batch in batched_dataset:
    batch = unpack(packed_batch)
    if total_samples >= N_SAMPLES:
        break
    ids = []
    texts = []
    metadatas = []
    for sample in batch:
        if total_samples >= N_SAMPLES:
            break
        try:
            article = sample["MedlineCitation"]["Article"]
            if not isinstance(article, dict):
                continue
            title = article.get("ArticleTitle", "")
            abstract = article.get("Abstract", {}).get("AbstractText", "")
            raw_authors = article.get("AuthorList", [])
            pmid = sample["MedlineCitation"]["PMID"]
            raw_date_completed = sample["MedlineCitation"]["DateCompleted"]
            raw_mesh_terms = [
                term
                for term in sample["MedlineCitation"]
                .get("MeshHeadingList", {})
                .get("MeshHeading", {})
                .get("DescriptorName", [])
            ]

            mesh_terms = ", ".join(raw_mesh_terms)
            authors_list = []
            for author in unpack(raw_authors.get("Author", {})):
                name = " ".join(
                    filter(
                        None, [author.get("ForeName", ""), author.get("LastName", "")]
                    )
                ).strip()
                if name:
                    authors_list.append(name)
            authors = ", ".join(authors_list)
            date_completed = f"{raw_date_completed['Year']:04d}-{raw_date_completed['Month']:02d}-{raw_date_completed['Day']:02d}"

            text = f"{title}\n{abstract}\nKeywords: {mesh_terms}"
            metadata = {
                "pmid": pmid,
                "title": title,
                "authors": authors,
                "mesh_terms": mesh_terms,
                "date_completed": date_completed,
            }
            ids.append(str(pmid))
            texts.append(text)
            metadatas.append(metadata)
        except Exception as e:
            print("Error processing sample:", sample)
            print("Error details:", e)
            continue
        total_samples += 1
    try:
        collection.add(
            documents=texts,
            metadatas=metadatas,
            ids=ids,
        )
        print(
            f"Added {len(texts)} documents to the collection. Total: {collection.count()} documents."
        )
    except Exception as e:
        print("Error adding documents to collection:", e)
