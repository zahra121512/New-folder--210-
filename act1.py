import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

def load_sentiment_model(model_name="distilbert-base-uncased-finetuned-sst-2-english"):
    """
    Loads a Hugging Face sentiment analysis pipeline.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    sentiment_pipeline = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)
    return sentiment_pipeline

def analyze_sentiment(text, sentiment_pipeline):
    """
    Analyzes the sentiment of the given text using the provided pipeline.
    """
    result = sentiment_pipeline(text)
    return result[0]  # Returns a dict with 'label' and 'score'

def main():
    print("Hugging Face Sentiment Analysis Tool")
    print("Type your text below (type 'exit' to quit):\n")
    sentiment_pipeline = load_sentiment_model()

    while True:
        user_input = input("Enter text: ")
        if user_input.lower() == 'exit':
            print("Exiting sentiment analysis tool.")
            break
        if not user_input.strip():
            print("Please enter some text.")
            continue
        result = analyze_sentiment(user_input, sentiment_pipeline)
        label = result['label']
        score = result['score']
        print(f"Sentiment: {label} (confidence: {score:.2f})\n")

if __name__ == "__main__":
    main()