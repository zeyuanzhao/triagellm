import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class MedLLM:
    def __init__(
        self,
        model_name="Qwen/Qwen3-4B",
        rag=False,
        device_map="auto",
        torch_dtype="auto",
        corpus_dir="./corpus",
        max_new_tokens=16384,
        thinking=True,
        batch_size=32,
    ):
        self.model_name = model_name
        self.rag = rag
        self.device_map = device_map
        self.corpus_dir = corpus_dir
        self.max_new_tokens = max_new_tokens
        self.thinking = thinking
        self.batch_size = batch_size

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map=device_map, torch_dtype=torch_dtype
        )
        self.model = torch.compile(self.model)

    def _generate(self, prompts: list | list[list]):
        single = False
        if not (
            isinstance(prompts, list) and all(isinstance(x, list) for x in prompts)
        ):
            prompts = [prompts]
            single = True
        results = []
        with torch.inference_mode():
            for i in range(0, len(prompts), self.batch_size):
                batch = prompts[i : i + self.batch_size]
                input_ids = self.tokenizer.apply_chat_template(
                    batch,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ).to(self.model.device)
                output_ids = self.model.generate(
                    **input_ids,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=True,
                    use_cache=True
                )
                for out_ids, in_ids in zip(output_ids, input_ids["input_ids"]):
                    output_text = self.tokenizer.decode(
                        out_ids[len(in_ids):], skip_special_tokens=True
                    )
                    results.append(output_text)
        return results[0] if single else results
    
    
if __name__ == "__main__":
    medllm = MedLLM()
    