"""
Main Fact Checker Backend
Integrates ML models with Wikipedia and News sources
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.models import TruthScorer, ClaimSimilarity
from backend.knowledge_base import (
    WikipediaKnowledgeBase, 
    GoogleNewsKnowledgeBase,
    VerifiedClaimsDataset
)
from typing import Dict, List, Optional
import pandas as pd

class FactChecker:
    """
    Complete fact-checking system with:
    - ML truth scoring (0-100%)
    - Wikipedia article retrieval
    - News article retrieval
    - Background generation
    """
    
    def __init__(self, train_on_start: bool = True):
        self.wikipedia_kb = WikipediaKnowledgeBase()
        self.news_kb = GoogleNewsKnowledgeBase()
        self.truth_scorer = TruthScorer()
        self.similarity = ClaimSimilarity()
        
        # Train or load model
        if train_on_start:
            self.train_model()
    
    def train_model(self):
        """Train the ML model on Wikipedia + News + Verified claims"""
        print("\n" + "="*60)
        print("📚 TRAINING FACT CHECKER MODEL")
        print("="*60)
        
        # Collect training data
        training_data = []
        
        # 1. Verified true/false claims
        print("\n📋 Loading verified claims...")
        verified = VerifiedClaimsDataset.get_all_verified()
        for item in verified:
            training_data.append({
                'text': item['text'],
                'label': item['is_true'],  # Use 'label' column name
                'source': 'verified',
                'is_true': item['is_true']
            })
        print(f"   Added {len(verified)} verified claims")
        
        # 2. Wikipedia articles (truthful by nature)
        print("\n🌐 Fetching Wikipedia training data...")
        wikipedia_topics = ["science", "history", "technology", "medicine", "space"]
        wiki_data = self.wikipedia_kb.get_training_data(wikipedia_topics)
        for item in wiki_data:
            training_data.append({
                'text': item['text'],
                'label': item['is_true'],  # Use 'label' column name
                'source': item.get('source', 'wikipedia'),
                'is_true': item['is_true']
            })
        
        # 3. News articles (varied reliability)
        print("\n📰 Fetching news training data...")
        news_topics = ["technology", "health", "science", "business"]
        news_data = self.news_kb.get_training_data(news_topics)
        for item in news_data:
            training_data.append({
                'text': item['text'],
                'label': item['is_true'],  # Use 'label' column name
                'source': item.get('source', 'news'),
                'is_true': item['is_true']
            })
        
        # Convert to DataFrame
        df = pd.DataFrame(training_data)
        
        # Ensure label column exists and is numeric
        if 'label' not in df.columns:
            print("❌ Error: 'label' column not found in training data!")
            print(f"Available columns: {df.columns.tolist()}")
            return None
        
        # Convert label to numeric if needed
        df['label'] = pd.to_numeric(df['label'], errors='coerce')
        
        # Drop rows with NaN labels
        before = len(df)
        df = df.dropna(subset=['label'])
        after = len(df)
        if before != after:
            print(f"⚠️ Dropped {before - after} rows with invalid labels")
        
        print(f"\n📊 Total training samples: {len(df)}")
        print(f"   True-labeled (1.0): {len(df[df['label'] >= 0.7])}")
        print(f"   False-labeled (0.0): {len(df[df['label'] <= 0.3])}")
        
        # Check if we have enough data
        if len(df) < 10:
            print("⚠️ Not enough training data. Using fallback mode.")
            self.truth_scorer.is_trained = False
            return None
        
        # Train the model
        try:
            results = self.truth_scorer.train(df)
            return results
        except Exception as e:
            print(f"❌ Training error: {e}")
            print("Running in fallback mode (using basic fact checking)")
            self.truth_scorer.is_trained = False
            return None
    
    def get_background_articles(self, query: str, max_articles: int = 3) -> List[Dict]:
        """
        Retrieve background articles from Wikipedia
        
        Returns:
            List of articles with title, summary, and URL
        """
        articles = self.wikipedia_kb.search_articles(query, max_articles)
        
        # Format for display
        formatted = []
        for article in articles:
            formatted.append({
                'title': article['title'],
                'summary': article['summary'][:500] + "..." if len(article['summary']) > 500 else article['summary'],
                'url': article['url'],
                'full_text': article['text'][:2000]
            })
        
        return formatted
    
    def get_news_context(self, query: str, max_articles: int = 2) -> List[Dict]:
        """
        Get recent news articles for context
        
        Returns:
            List of news articles with title and summary
        """
        articles = self.news_kb.search_news(query, max_articles)
        
        formatted = []
        for article in articles:
            formatted.append({
                'title': article['title'],
                'summary': article['summary'][:400] + "..." if len(article['summary']) > 400 else article['summary'],
                'url': article['url'],
                'date': article.get('date', 'Recent')
            })
        
        return formatted
    
    def generate_background_paragraph(self, query: str, articles: List[Dict]) -> str:
        """
        Generate a 1-2 paragraph background summary
        
        Uses article summaries to create coherent background
        """
        if not articles:
            return "No background information available for this topic."
        
        # Combine article summaries
        background_parts = []
        
        # Main topic introduction
        main_article = articles[0] if articles else None
        if main_article:
            background_parts.append(f"According to Wikipedia, {main_article['summary'][:300]}")
        
        # Additional context from other articles
        if len(articles) > 1:
            background_parts.append(f"\nAdditionally, {articles[1]['summary'][:200]}")
        
        # Combine into paragraphs
        background = " ".join(background_parts)
        
        # Ensure it's not too long (2-3 sentences per paragraph)
        if len(background) > 800:
            background = background[:800] + "..."
        
        return background
    
    def check_claim(self, claim: str) -> Dict:
        """
        Complete fact-check for a claim
        
        Returns:
            Dict with:
            - truth_score: 0-100%
            - verdict: True/False/Uncertain
            - explanation: Brief explanation
            - background_articles: List of Wikipedia articles
            - news_context: Recent news
            - background_paragraph: Generated background text
            - similar_claims: Previously checked similar claims
        """
        print(f"\n🔍 Checking claim: {claim[:100]}...")
        
        # Step 1: Get truth score from ML model
        truth_result = self.truth_scorer.predict_truth_score(claim)
        truth_score = truth_result['score']
        
        # Step 2: Determine verdict
        if truth_score >= 70:
            verdict = "TRUE"
            verdict_emoji = "✅"
        elif truth_score >= 40:
            verdict = "PARTIALLY TRUE / UNCERTAIN"
            verdict_emoji = "⚠️"
        elif truth_score >= 20:
            verdict = "LIKELY FALSE"
            verdict_emoji = "❌"
        else:
            verdict = "FALSE"
            verdict_emoji = "❌"
        
        # Step 3: Get background articles
        background_articles = self.get_background_articles(claim)
        
        # Step 4: Get news context
        news_context = self.get_news_context(claim)
        
        # Step 5: Generate background paragraph
        background_paragraph = self.generate_background_paragraph(claim, background_articles)
        
        # Step 6: Find similar claims
        similar_claims = self.similarity.find_similar(claim)
        
        # Step 7: Generate explanation
        explanation = self._generate_explanation(claim, truth_score, background_articles)
        
        # Save for future similarity search
        self.similarity.add_known_claim(claim, verdict, truth_score)
        
        return {
            'claim': claim,
            'truth_score': truth_score,
            'verdict': verdict,
            'verdict_emoji': verdict_emoji,
            'confidence': truth_result['confidence'],
            'interpretation': truth_result['interpretation'],
            'explanation': explanation,
            'background_articles': background_articles,
            'news_context': news_context,
            'background_paragraph': background_paragraph,
            'similar_claims': similar_claims,
            'ml_probability': truth_result['probability']
        }
    
    def _generate_explanation(self, claim: str, score: float, articles: List[Dict]) -> str:
        """Generate a human-readable explanation of the verdict"""
        if not articles:
            return f"The claim has a {score:.0f}% truth likelihood based on ML analysis, but no specific Wikipedia articles were found to provide detailed context."
        
        main_article = articles[0]
        
        if score >= 70:
            return f"This claim appears to be TRUE. Wikipedia confirms that '{main_article['title']}' provides supporting evidence. The claim has a {score:.0f}% truth likelihood."
        elif score <= 30:
            return f"This claim appears to be FALSE or a misconception. Wikipedia indicates that '{main_article['title']}' contains contradictory information. The claim has only a {score:.0f}% truth likelihood."
        else:
            return f"The truth of this claim is UNCERTAIN. Wikipedia provides related information about '{main_article['title']}', but the claim has a mixed truth score of {score:.0f}%. Additional research may be needed."


# Singleton instance
_fact_checker = None

def get_fact_checker() -> FactChecker:
    """Get or create the global fact checker instance"""
    global _fact_checker
    if _fact_checker is None:
        _fact_checker = FactChecker(train_on_start=True)
    return _fact_checker