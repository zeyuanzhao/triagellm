from dotenv import load_dotenv

from functions.RAG import SentenceTransformerEF

load_dotenv()

import os
import pandas as pd
import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from datasets import load_dataset, IterableDataset
from concurrent.futures import ThreadPoolExecutor

N_SAMPLES = 5000000
BATCH_SIZE = 256
BUFFER_SIZE = 250000
SEED = 42
DEVICE = "cuda"
EMBEDDING_MODEL = "abhinand/MedEmbed-small-v0.1"


def unpack(batch):
    return [dict(zip(batch.keys(), values)) for values in zip(*batch.values())]


if __name__ == "__main__":

    client = chromadb.PersistentClient(path="rag_data/chroma_db")
    ef = SentenceTransformerEF(embedding_model=EMBEDDING_MODEL)

    collection = client.get_or_create_collection(
        name="rag", embedding_function=ef  # type: ignore[arg-type]
    )

    dataset = load_dataset("z1az/pubmed", streaming=True, split="train")
    batched_dataset = dataset.batch(batch_size=BATCH_SIZE)  # type: ignore

    decay = 1.035
    years = list(range(1970, 2025))
    max_per_year = {y: decay ** (y - 2010) for y in years}
    max_per_year = {
        y: int(N_SAMPLES * v / sum(max_per_year.values()))
        for y, v in max_per_year.items()
    }

    total_samples_per_year = {y: 0 for y in years}
    total_samples = 0

    executor = ThreadPoolExecutor(max_workers=1)
    future = None

    for packed_batch in batched_dataset:
        batch = unpack(packed_batch)
        if total_samples >= N_SAMPLES:
            break
        ids = []
        texts = []
        metadatas = []

        empty_abstracts = 0
        years_maxed = set()
        for sample in batch:
            if total_samples >= N_SAMPLES:
                break
            try:
                article = sample["MedlineCitation"]["Article"]
                if not isinstance(article, dict):
                    continue
                title = article.get("ArticleTitle", "")
                abstract = article.get("Abstract", {}).get("AbstractText", "")

                if abstract == "" or abstract is None:
                    empty_abstracts += 1
                    continue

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

                year = raw_date_completed.get("Year", 0)
                if year not in years:
                    print(f"Year not in range for article {pmid}: {year}")
                    continue
                if total_samples_per_year[year] >= max_per_year[year]:
                    years_maxed.add(year)
                    continue

                mesh_terms = ", ".join(raw_mesh_terms)
                authors_list = []
                for author in unpack(raw_authors.get("Author", {})):
                    name = " ".join(
                        filter(
                            None,
                            [author.get("ForeName", ""), author.get("LastName", "")],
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

                total_samples += 1
                total_samples_per_year[year] += 1

                if total_samples_per_year[year] >= max_per_year[year]:
                    print(
                        f"Reached max samples for year {year}: {total_samples_per_year[year]} samples."
                    )
            except Exception as e:
                print("Error processing sample:", sample)
                print("Error details:", e)
                continue
        try:
            print(
                f"Processed batch with {len(texts)} texts and {empty_abstracts} empty abstracts. Years maxed: {[f'{y} ({total_samples_per_year[y]})' for y in years_maxed]}.",
                end=" ",
            )
            if future:
                future.result()  # Wait for previous insert to complete

            # Submit this batch insert to run in background
            if texts:
                future = executor.submit(
                    collection.add,
                    documents=texts,
                    metadatas=metadatas,
                    ids=ids,
                )
                print(
                    f"Submitted {len(texts)} documents to background insertion. Total so far: {total_samples} samples.", end=""
                )
            print("")

        except Exception as e:
            print("Error submitting documents to collection:", e)

    # Final wait to make sure last batch completes
    if future:
        future.result()
        print(
            f"Final background insert completed. Collection now has {collection.count()} documents."
        )
