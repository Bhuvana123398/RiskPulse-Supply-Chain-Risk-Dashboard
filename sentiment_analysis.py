import pandas as pd
from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize
api = NewsApiClient(api_key='98f0c29f8424465fb03011f79e605d1e')
analyzer = SentimentIntensityAnalyzer()
regions = ['Western Europe', 'South Asia', 'Central America', 'Oceania', 'Southeast Asia']
results = []

# Fetch & Score
for region in regions:
    articles = api.get_everything(q=f'{region} AND shipping AND (delay OR strike)', language='en')
    scores = [analyzer.polarity_scores(a['title'])['compound'] for a in articles['articles']]
    avg_sent = sum(scores) / len(scores) if scores else 0
    # Convert sentiment (-1 to 1) to Risk Score (0 to 10)
    risk_score = round((1 - avg_sent) * 5, 2)
    results.append({'Region': region, 'Sentiment_Risk': risk_score})

# Save output
pd.DataFrame(results).to_csv('../data/sentiment_scores.csv', index=False)
print("Sentiment data generated successfully.")