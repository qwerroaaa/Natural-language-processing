#слова: голос и правда

import torch
from torch.nn import functional as F
from transformers import BertForMaskedLM, BertTokenizer

def predict(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt")
    mask_position = torch.where(
        inputs["input_ids"][0] == tokenizer.mask_token_id
    )[0].item()

    with torch.inference_mode():
        output = model(**inputs)
        mask_logits = output.logits[0, mask_position, :]
        probabilities = F.softmax(mask_logits, dim=-1)
        top = torch.topk(probabilities, k=10)

    words = [tokenizer.decode([token_id]) for token_id in top.indices.tolist()]
    return list(zip(words, top.values.tolist()))


def main():
    tokenizer = BertTokenizer.from_pretrained("google-bert/bert-base-multilingual-uncased")
    model = BertForMaskedLM.from_pretrained("google-bert/bert-base-multilingual-uncased", return_dict=True).eval()

    text = "Местная газета называлась «Совесть и " + tokenizer.mask_token + " народа»."
    predictions = predict(text, tokenizer, model)

    print(text)
    ranks = {}
    for rank, (word, probability) in enumerate(predictions, start=1):
        print(f"{rank:2}. {word:<16} {probability:.2%}")
        ranks[word] = rank

if __name__ == "__main__":
    main()
