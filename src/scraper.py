import pandas as pd
from google_play_scraper import search, reviews, Sort

def search_apps(query, lang, country):
    return search(query.strip(), lang=lang, country=country, n_hits=10)

def fetch_reviews(app, count, lang, country):
    rows, _ = reviews(app['appId'], lang=lang, country=country, sort=Sort.NEWEST, count=count)
    return pd.DataFrame([dict(app_id=app['appId'], app_name=app['title'], review_id=r['reviewId'], content=r.get('content'), score=r.get('score'), thumbs_up=r.get('thumbsUpCount',0), at=r.get('at')) for r in rows])
