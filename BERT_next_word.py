import torch
import re
from transformers import BertTokenizer, BertForMaskedLM
# -------------------------------
# Load Pretrained BERT
# -------------------------------
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertForMaskedLM.from_pretrained("bert-base-uncased")
model.eval()  # Set model to evaluation mode
# -------------------------------
# Helper Function to Clean Tokens
# -------------------------------
def clean_token(token):
    """Remove subword tokens and keep valid words only."""
    token = token.replace("##", "").strip()
    if re.fullmatch(r"[a-zA-Z]{2,}", token):  # Only alphabetic words with length >=2
        return token
    return None
# -------------------------------
# Function to Predict Next Word
# -------------------------------
def predict_next_word(sentence, top_k=30):
    """  Predicts the next word for a given sentence using BERT masked language model.
    Args:
        sentence (str): Input text.
        top_k (int): Number of top predictions to consider.
    Returns:
        List of top 5 predicted words."""
    # Append mask token to the sentence
    text = sentence.strip() + " [MASK]"
    inputs = tokenizer(text, return_tensors="pt")
    # Find mask token index
    mask_index = (inputs["input_ids"] == tokenizer.mask_token_id).nonzero(as_tuple=True)[1]
    with torch.no_grad():
        logits = model(**inputs).logits  # BERT logits
    # Get predictions for masked token
    mask_logits = logits[0, mask_index, :]
    top_ids = torch.topk(mask_logits, top_k, dim=1).indices[0].tolist()
    predictions = []
    for tid in top_ids:
        token = tokenizer.decode([tid])
        word = clean_token(token)
        if word and word not in predictions:
            predictions.append(word)
    return predictions[:5]
# -------------------------------
# User Interaction
# -------------------------------
print("BERT Next Word Predictor (type 'exit' to quit)")
while True:
    sentence = input("\nEnter a sentence: ")
    if sentence.lower() == "exit":
        break
    print("Top predictions:", predict_next_word(sentence))

