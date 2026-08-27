import os
import pandas as pd
from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dotenv import load_dotenv

# Project paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

data_path = os.path.join(
    PROJECT_DIR,
    "data",
    "DataCoSupplyChainDataset.csv"
)

output_path = os.path.join(
    PROJECT_DIR,
    "data",
    "sentiment_scores.csv"
)

# Load API key
load_dotenv(os.path.join(PROJECT_DIR, ".env"))

api_key = os.getenv("NEWS_API_KEY")

if not api_key:
    raise ValueError("NEWS_API_KEY was not found in the .env file.")

api = NewsApiClient(api_key=api_key)
analyzer = SentimentIntensityAnalyzer()

# Load DataCo dataset
df = pd.read_csv(data_path, encoding="latin1")

# Get every Order Region from DataCo
regions = sorted(
    df["Order Region"]
    .dropna()
    .astype(str)
    .str.strip()
    .unique()
)

print(f"Found {len(regions)} regions:")
print(regions)

results = []

for region in regions:
    try:
        articles = api.get_everything(
            q=f'"{region}" AND (shipping OR logistics OR supply chain)',
            language="en",
            sort_by="relevancy",
            page_size=100
        )

        titles = [
            article["title"]
            for article in articles["articles"]
            if article.get("title")
        ]

        scores = [
            analyzer.polarity_scores(title)["compound"]
            for title in titles
        ]

        if scores:
            avg_sentiment = sum(scores) / len(scores)

            sentiment_risk = round(
                (1 - avg_sentiment) * 5,
                2
            )

            headline_scores = [
                (
                    title,
                    analyzer.polarity_scores(title)["compound"]
                )
                for title in titles
            ]

            top_risk_headline = min(
                headline_scores,
                key=lambda x: x[1]
            )[0]

        else:
            sentiment_risk = None
            top_risk_headline = "No relevant articles found"

        results.append({
            "Region": region,
            "Sentiment_Risk": sentiment_risk,
            "Article_Count": len(titles),
            "Top_Risk_Headline": top_risk_headline
        })

        print(
            f"{region}: "
            f"Risk={sentiment_risk}, "
            f"Articles={len(titles)}"
        )

    except Exception as e:
        print(f"Error processing {region}: {e}")

        results.append({
            "Region": region,
            "Sentiment_Risk": None,
            "Article_Count": 0,
            "Top_Risk_Headline": "API request failed"
        })

output = pd.DataFrame(results)
output.to_csv(output_path, index=False)

print("\nSentiment analysis completed.")
print(f"Saved to: {output_path}")