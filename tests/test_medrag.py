corpus = input("Corpus: ").strip() or "MedCorp"
gpus = input("GPUS: ").strip()
cache = input("Retrieve Documents (y/n): ").strip().lower() == "y"

import os 

if gpus:
    os.environ['CUDA_VISIBLE_DEVICES'] = gpus

import sys
from functions.MedRAG import RetrievalSystem
from functions.LLM import generate_responses, separate_thinking
import regex
import time


print("Loading retrieval system...")
retriever = RetrievalSystem("MedCPT", corpus, "./MedRAG/corpus", cache=cache, device=f"cuda")

rrf_k = 100
k = 32
k_per_query = 4
system_message = "You are an AI medical assistant. Given medical data such as HPI, patient info, and initial vitals, generate 8 clinically relevant questions to query against a medical corpus. Wrap each question in a <query>{QUERY}</query> tag and separate by one newline."

def multiline_input(prompt):
    print("(ctrl+d) " +prompt, end="", flush=True)
    user_input = sys.stdin.read().strip()
    print("", flush=True)
    return user_input

while True:
    try:
        command = input("Command: ")
        if command.lower() == "exit":
            sys.exit(0)
        elif command.lower() == "query":
            query = multiline_input("Query: ")
            start_time = time.time()
            snippets, scores = retriever.retrieve(query, rrf_k=rrf_k, k=k)
            end_time = time.time()
            print(f"Retrieval time: {end_time - start_time:.2f} seconds")
            formatted_result = [
                "Document [{:d}] (Score: {:.4f}) (Title: {:s}) {:s}".format(
                    idx,
                    scores[idx],
                    snippets[idx]["title"],
                    snippets[idx]["content"],
                )
                for idx in range(len(snippets))
            ]
            print("\n".join(formatted_result))
        elif command.lower() == "config":
            rrf_k = int(x) if (x := input("rrf_k: ").strip()) else rrf_k
            k = int(x) if (x := input("k: ").strip()) else k
            k_per_query = int(x) if (x := input("k_per_query: ").strip()) else k_per_query
            print(f"Configuration updated: rrf_k={rrf_k}, k={k}, k_per_query={k_per_query}")
        elif command.lower() == "llm_config":
            gpu = int(x) if (x := input("GPU: ").strip()) else gpu
            system_message = x if (x := multiline_input("System message: ")) else system_message
            print(f"LLM configuration updated: GPU={gpu}, System message: {system_message}")
        elif command.lower() == "llm_query":
            query_text = multiline_input("Query text: ")
            messages = [[
                {"role": "system", "content": system_message},
                {"role": "user", "content": query_text}
            ]]
            llm_response = generate_responses(messages, model="Qwen/Qwen3-8B", device_map="auto")
            thinking, queries = separate_thinking(llm_response)
            thinking = thinking[0]
            queries = queries[0]
            queries = regex.findall(r"<query>(.*?)</query>", queries, flags=regex.DOTALL)
            queries = [q.strip() for q in queries if q.strip()]
            print(f"Thinking: {thinking}")
            print(f"Queries: {queries}")
            snippets = []
            scores = []
            start_time = time.time()
            snippets, scores = retriever.retrieve(queries, rrf_k=rrf_k, k=k_per_query)
            end_time = time.time()
            print(f"Retrieval time: {end_time - start_time:.2f} seconds")
            formatted_result = [
                "Document [{:d}] (Score: {:.4f}) (Title: {:s}) {:s}".format(
                    idx,
                    scores[idx],
                    snippets[idx]["title"],
                    snippets[idx]["content"],
                )
                for idx in range(len(snippets))
            ]
            print("\n".join(formatted_result))
    except Exception as e:
        print(f"Error: {e}")
        continue
    except KeyboardInterrupt:
        print("Keyboard Interrupt. 'exit' to exit.")
        continue