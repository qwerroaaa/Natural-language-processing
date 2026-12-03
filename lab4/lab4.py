from sys import argv

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


MODEL_NAME = "ai-forever/rugpt3large_based_on_gpt2"
PROMPT = "Почему люди объединяются? В чём же их"


def generate(model, tokenizer, text):
    inputs = tokenizer(text, return_tensors="pt")
    with torch.inference_mode():
        torch.manual_seed(116)
        output = model.generate(
            **inputs,
            max_new_tokens=6,
            top_k=3,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    prompt_length = inputs["input_ids"].shape[1]
    return tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True)


def main():
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME).eval()
    text = argv[1] if len(argv) > 1 else PROMPT

    print("Промпт:", text)
    print("Продолжение:", generate(model, tokenizer, text).strip())


if __name__ == "__main__":
    main()
