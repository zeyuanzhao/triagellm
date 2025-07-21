import re
import time
import torch
from tqdm import tqdm
from transformers import pipeline


def generate_responses(
    messages,
    model="Qwen/Qwen3-4B",
    torch_dtype=torch.float16,
    device_map={"": "cuda:0"},
    model_kwargs=None,
    max_batch_tokens=32000,
    max_new_tokens=16384,
    expected_length=512,
    batch_size=None,
):

    # DEBUG: Logging
    # transformers.logging.set_verbosity_info()

    # DEBUG: Print gpu status before loading the model
    # print("GPU status before model loading:")
    # print_gpu_utilization()


    # Special handling for very large models (e.g., Qwen3-32B)
    if (isinstance(model, str) and ("32B" in model or "Qwen3-32B" in model)):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print("Using manual loading for:", model)
        model_obj = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch_dtype, device_map=device_map)
        tokenizer = AutoTokenizer.from_pretrained(model)
        generator = pipeline(
            "text-generation",
            model=model_obj,
            tokenizer=tokenizer,
            torch_dtype=torch_dtype,
            device_map=None,  # Already set in model_obj
            model_kwargs=model_kwargs,
        )
    else:
        generator = pipeline(
            "text-generation",
            model=model,
            torch_dtype=torch_dtype,
            device_map=device_map,
            model_kwargs=model_kwargs,
        )

    # DEBUG: Print gpu status after loading the model
    # print("\nGPU status after model loading:")
    # print_gpu_utilization()

    # DEBUG: Print device mapping to confirm GPU usage
    if hasattr(generator.model, "hf_device_map"):
        print("\nModel device mapping:", generator.model.hf_device_map)
    else:
        print("\nModel device:", next(generator.model.parameters()).device)


    # Use the correct tokenizer reference
    tokenizer_ref = getattr(generator, "tokenizer", None)
    if tokenizer_ref is None:
        try:
            tokenizer_ref = tokenizer  # from local scope if loaded manually
        except NameError:
            raise RuntimeError("Tokenizer not found in pipeline or local scope.")

    # Setup tokenizer
    if tokenizer_ref.pad_token is None:
        tokenizer_ref.pad_token = tokenizer_ref.eos_token
    tokenizer_ref.padding_side = "left"

    # Tokenize messages and get lengths
    token_lens = [
        len(tokenizer_ref.apply_chat_template(msg, tokenize=True))
        for msg in messages
    ]

    # Sort messages by length
    sort_order = range(len(messages))
    sorted_pairs = sorted(zip(messages, token_lens, sort_order), key=lambda x: x[1])
    messages_sorted, token_lens_sorted, sort_order = zip(*sorted_pairs)

    # Pack messages into batches based on token budget
    batches = []
    current_batch = []
    current_tokens = 0
    if batch_size is None:
        for msg, tok_len in zip(messages_sorted, token_lens_sorted):
            total_len = tok_len + expected_length
            if current_tokens + total_len > max_batch_tokens:
                batches.append(current_batch)
                current_batch = [msg]
                current_tokens = total_len
            else:
                current_batch.append(msg)
                current_tokens += total_len
        if current_batch:
            batches.append(current_batch)
    else:
        # If batch_size is specified, create fixed-size batches
        for i in range(0, len(messages_sorted), batch_size):
            batch = messages_sorted[i : i + batch_size]
            batches.append(batch)

    # Generate responses using dynamically packed batches
    results = []
    start_time = time.time()
    print(
        "Start time: ", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_time))
    )
    for batch in tqdm(batches, desc="Generating responses"):
        batch_start = time.time()
        batch_results = generator(
            batch,
            batch_size=len(batch),
            max_new_tokens=max_new_tokens,
            return_full_text=False,
            clean_up_tokenization_spaces=True,
        )

        if batch_results:
            results.extend(batch_results)

        # DEBUG: Print token lengths
        # token_lens = [
        #     len(generator.tokenizer.apply_chat_template(msg, tokenize=True))
        #     for msg in batch
        # ]
        # print("Longest token length in batch: ", max(token_lens))
        # print("Average token length in batch: ", sum(token_lens) / len(token_lens))
        # print("Shortest token length in batch: ", min(token_lens))

        # DEBUG: Print time taken for batch
        batch_time = time.time() - batch_start
        print(
            f"Batch processed in {batch_time:.2f} seconds ({batch_time/len(batch):.2f}s per prompt, {len(batch)} prompts)"
        )

    # DEBUG: Print time taken per batch and per prompt
    total_time = time.time() - start_time
    print(
        f"Total generation time: {total_time:.2f} seconds for {len(messages)} prompts"
    )
    print(f"Average time per prompt: {total_time/len(messages):.2f} seconds")

    # Unsort results to match original order
    unsorted_pairs = sorted(zip(results, sort_order), key=lambda x: x[1])
    results, _ = zip(*unsorted_pairs)

    return results


def separate_thinking(results):
    # Separate thinking content
    thinking_contents = []
    output_contents = []

    for result in results:
        try:
            if isinstance(result, list) and len(result) > 0:
                generated_text = result[0]["generated_text"]
            elif isinstance(result, dict):
                generated_text = result["generated_text"]
            else:
                generated_text = str(result)

            thinking_match = re.search(
                r"<think>\n(.+?)</think>", generated_text, flags=re.DOTALL
            )
            thinking_content = (
                thinking_match.group(0).strip()
                if thinking_match
                else "<think>NO THINKING</think>"
            )

            if thinking_match:
                output_content = generated_text[thinking_match.end() :].strip()
            elif "<think>" in generated_text and not thinking_match:
                output_content = "NO OUTPUT"
                thinking_content = generated_text.strip()
            else:
                output_content = generated_text.strip()

            thinking_contents.append(thinking_content)
            output_contents.append(output_content)
        except Exception as e:
            print(f"Error processing result: {e}")
            print(f"Result type: {type(result)}, Result: {result}")
            thinking_contents.append("error")
            output_contents.append("error")

    return thinking_contents, output_contents


def print_gpu_utilization():
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(
                f"  Memory allocated: {torch.cuda.memory_allocated(i)/1024**3:.2f} GB"
            )
            print(f"  Memory reserved: {torch.cuda.memory_reserved(i)/1024**3:.2f} GB")
            print(
                f"  Memory free: {(torch.cuda.get_device_properties(i).total_memory - torch.cuda.memory_reserved(i))/1024**3:.2f} GB"
            )
    else:
        print("CUDA not available")
