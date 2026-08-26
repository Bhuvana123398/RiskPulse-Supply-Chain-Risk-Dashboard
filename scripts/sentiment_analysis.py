import os
import pandas as pd
from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("NEWS_API_KEY")
api = NewsApiClient(api_key=api_key)

analyzer = SentimentIntensityAnalyzer()

regions = [
    'Western Europe',
    'South Asia',
    'Central America',
    'Oceania',
    'Southeast Asia'
]

results = []

for region in regions:
    articles = api.get_everything(
        q=f'{region} AND shipping AND (delay OR strike)',
        language='en'
    )

    scores = [
        analyzer.polarity_scores(a['title'])['compound']
        for a in articles['articles']
    ]

    avg_sent = sum(scores) / len(scores) if scores else 0

    risk_score = round((1 - avg_sent) * 5, 2)

    results.append({
        'Region': region,
        'Sentiment_Risk': risk_score
    })

pd.DataFrame(results).to_csv(
    'sentiment_scores.csv',
    index=False
)

print("Sentiment data generated successfully.")