"""
Knowledge Base for Fact Checking
Gathers and processes data from Wikipedia and Google News
"""

import wikipedia
import requests
from bs4 import BeautifulSoup
from newspaper import Article
import json
import os
import time
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import hashlib

class WikipediaKnowledgeBase:
    """Gather knowledge from Wikipedia for training"""
    
    def __init__(self, cache_dir: str = "data/wikipedia_cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    
    def _get_cache_key(self, query: str) -> str:
        """Generate cache key from query"""
        return hashlib.md5(query.encode()).hexdigest() + '.json'
    
    def _cache_get(self, query: str) -> Optional[Dict]:
        """Get from cache"""
        cache_file = os.path.join(self.cache_dir, self._get_cache_key(query))
        if os.path.exists(cache_file):
            with open(cache_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None
    
    def _cache_set(self, query: str, data: Dict):
        """Save to cache"""
        cache_file = os.path.join(self.cache_dir, self._get_cache_key(query))
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)
    
    def search_articles(self, query: str, max_articles: int = 5) -> List[Dict]:
        """Search and retrieve Wikipedia articles"""
        cached = self._cache_get(query)
        if cached:
            return cached.get('articles', [])
        
        articles = []
        try:
            # Search for relevant articles
            search_results = wikipedia.search(query, results=max_articles)
            
            for title in search_results:
                try:
                    page = wikipedia.page(title, auto_suggest=False)
                    
                    articles.append({
                        'title': title,
                        'text': page.content[:5000],  # Limit length
                        'summary': page.summary,
                        'url': page.url,
                        'categories': page.categories[:10]
                    })
                    time.sleep(0.5)  # Be respectful to Wikipedia API
                except Exception as e:
                    print(f"Error fetching {title}: {e}")
                    continue
        except Exception as e:
            print(f"Search error: {e}")
        
        self._cache_set(query, {'articles': articles, 'timestamp': datetime.now().isoformat()})
        return articles
    
    def get_training_data(self, topics: List[str]) -> List[Dict]:
        """
        Get training data from Wikipedia
        True statements are from Wikipedia articles
        """
        training_data = []
        
        for topic in topics:
            print(f"📚 Fetching Wikipedia data for: {topic}")
            articles = self.search_articles(topic, max_articles=3)
            
            for article in articles:
                # Split article into sentences/paragraphs for training
                paragraphs = article['text'].split('\n\n')
                for para in paragraphs[:5]:  # First 5 paragraphs
                    if len(para) > 100:  # Only substantial paragraphs
                        training_data.append({
                            'text': para,
                            'is_true': 1,  # Wikipedia content is considered factual
                            'source': 'wikipedia',
                            'topic': topic
                        })
        
        print(f"   Generated {len(training_data)} training examples from Wikipedia")
        return training_data


class GoogleNewsKnowledgeBase:
    """Gather knowledge from Google News for training"""
    
    def __init__(self, cache_dir: str = "data/news_cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def search_news(self, query: str, max_articles: int = 5) -> List[Dict]:
        """
        Search for news articles using Google News RSS
        Free alternative to paid News API
        """
        articles = []
        
        try:
            # Use Google News RSS feed (free)
            url = f"https://news.google.com/rss/search?q={query.replace(' ', '+')}"
            response = self.session.get(url, timeout=10)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'xml')
                items = soup.find_all('item')[:max_articles]
                
                for item in items:
                    title = item.find('title').text if item.find('title') else ""
                    link = item.find('link').text if item.find('link') else ""
                    description = item.find('description').text if item.find('description') else ""
                    pub_date = item.find('pubDate').text if item.find('pubDate') else ""
                    
                    # Try to extract full article text
                    article_text = self._extract_article_text(link)
                    
                    articles.append({
                        'title': title,
                        'text': article_text if article_text else description,
                        'summary': description,
                        'url': link,
                        'source': 'google_news',
                        'date': pub_date
                    })
                    
                    time.sleep(0.5)  # Rate limiting
            
            return articles
            
        except Exception as e:
            print(f"News search error: {e}")
            return []
    
    def _extract_article_text(self, url: str) -> str:
        """Extract main article text using newspaper3k"""
        try:
            article = Article(url)
            article.download()
            article.parse()
            return article.text[:3000]  # Limit length
        except:
            return ""
    
    def get_training_data(self, topics: List[str]) -> List[Dict]:
        """
        Get training data from news articles
        Note: News articles require reliability assessment
        """
        training_data = []
        
        # Reliable news sources (higher weight)
        reliable_sources = ['reuters.com', 'apnews.com', 'bbc.com', 'nytimes.com', 
                           'wsj.com', 'economist.com', 'bloomberg.com']
        
        for topic in topics:
            print(f"📰 Fetching news data for: {topic}")
            articles = self.search_news(topic, max_articles=3)
            
            for article in articles:
                # Determine reliability based on source
                is_reliable = any(source in article['url'].lower() for source in reliable_sources)
                
                # Split article into paragraphs
                paragraphs = article['text'].split('\n\n')
                for para in paragraphs[:3]:  # First 3 paragraphs
                    if len(para) > 100:
                        # Weight based on source reliability
                        truth_value = 0.8 if is_reliable else 0.5
                        training_data.append({
                            'text': para,
                            'is_true': truth_value,  # Not 100% certain
                            'source': 'news',
                            'topic': topic,
                            'reliability': 'high' if is_reliable else 'medium'
                        })
        
        print(f"   Generated {len(training_data)} training examples from news")
        return training_data


class VerifiedClaimsDataset:
    """
    Dataset of known true/false claims for training
    Based on common misconceptions and verified facts
    """
    
    @staticmethod
    def get_known_true_claims() -> List[Dict]:
        """Commonly known true statements"""
        return [
            {"text": "Water boils at 100 degrees Celsius at sea level", "is_true": 1},
            {"text": "The Earth orbits the Sun", "is_true": 1},
            {"text": "Humans have 46 chromosomes", "is_true": 1},
            {"text": "The Great Wall of China is the longest wall in the world", "is_true": 1},
            {"text": "Marie Curie won Nobel Prizes in both Physics and Chemistry", "is_true": 1},
            {"text": "The Amazon rainforest produces about 20% of the world's oxygen", "is_true": 1},
            {"text": "Mount Everest is the highest mountain above sea level", "is_true": 1},
            {"text": "The Mona Lisa is painted by Leonardo da Vinci", "is_true": 1},
            {"text": "The Pacific Ocean is the largest ocean on Earth", "is_true": 1},
            {"text": "Diamonds are made of carbon atoms", "is_true": 1},
        ]
    
    @staticmethod
    def get_known_false_claims() -> List[Dict]:
        """Common misconceptions and false claims"""
        return [
            {"text": "Humans only use 10% of their brain", "is_true": 0},
            {"text": "The Great Wall of China is visible from space with naked eye", "is_true": 0},
            {"text": "Napoleon Bonaparte was extremely short", "is_true": 0},
            {"text": "Vaccines cause autism", "is_true": 0},
            {"text": "Cracking your knuckles causes arthritis", "is_true": 0},
            {"text": "Sugar makes children hyperactive", "is_true": 0},
            {"text": "You need to drink 8 glasses of water per day", "is_true": 0},
            {"text": "Shaving makes hair grow back thicker", "is_true": 0},
            {"text": "Different parts of the tongue detect different tastes", "is_true": 0},
            {"text": "Eating turkey makes you sleepy due to tryptophan", "is_true": 0},
        ]
    
    @staticmethod
    def get_all_verified() -> List[Dict]:
        """Combine all verified claims"""
        return VerifiedClaimsDataset.get_known_true_claims() + \
               VerifiedClaimsDataset.get_known_false_claims()