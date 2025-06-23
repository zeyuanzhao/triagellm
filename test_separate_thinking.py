from functions.LLM import separate_thinking

results = [
    {
        "generated_text": "<think>\nTest test"
    },
    {
        "generated_text": "<think>\nTest test\n</think>Output content"
    },
    {
        "generated_text": "Test test \n"
    }
]

thinking_contents, output_contents = separate_thinking(results)
print("Thinking Contents:", thinking_contents)
print("Output Contents:", output_contents)