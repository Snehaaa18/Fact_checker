"""
ML Models for Truth Scoring
Trains on Wikipedia and Google News to predict claim accuracy
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
from sentence_transformers import SentenceTransformer
import joblib
import os
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class TruthScorer:
    """
    ML model that predicts truthfulness of claims (0-100% scale)
    Trains on Wikipedia facts and news articles
    """
    
    def __init__(self, model_path: str = "models/truth_scorer.pkl"):
        self.model_path = model_path
        self.vectorizer = None
        self.model = None
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')  # Free, local embeddings 
        self.is_trained = False
        
        # Create models directory
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # Load existing model if available
        self._load_model()
    
    def _load_model(self):
        """Load pre-trained model if exists"""
        if os.path.exists(self.model_path):
            try:
                saved = joblib.load(self.model_path)
                self.model = saved['model']
                self.vectorizer = saved['vectorizer']
                self.is_trained = True
                print("✅ Loaded pre-trained truth scorer")
            except:
                print("⚠️ Could not load saved model, will train fresh")
    
    def _save_model(self):
        """Save trained model"""
        joblib.dump({
            'model': self.model,
            'vectorizer': self.vectorizer
        }, self.model_path)
        print(f"✅ Model saved to {self.model_path}")
    
    def prepare_training_data(self, wikipedia_articles: List[Dict], news_articles: List[Dict]) -> pd.DataFrame:
        """
        Prepare training data from Wikipedia and news sources
        
        Args:
            wikipedia_articles: List of dicts with 'text' and 'is_true' (1 for true, 0 for false)
            news_articles: List of dicts with 'text' and 'is_true'
        
        Returns:
            DataFrame with features and labels
        """
        data = []
        
        # Process Wikipedia articles
        for article in wikipedia_articles:
            data.append({
                'text': article['text'],
                'label': article.get('is_true', 1),  # Wikipedia is generally true
                'source': 'wikipedia'
            })
        
        # Process news articles (label based on source reliability)
        for article in news_articles:
            data.append({
                'text': article['text'],
                'label': article.get('is_true', 1),
                'source': article.get('source', 'news')
            })
        
        return pd.DataFrame(data)
    
    def extract_features(self, texts: List[str]) -> np.ndarray:
        """
        Extract features from text using multiple methods
        
        Features include:
        1. TF-IDF vectors
        2. Sentence embeddings
        3. Basic text statistics
        """
        if self.vectorizer is None:
            self.vectorizer = TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                stop_words='english'
            )
            tfidf_features = self.vectorizer.fit_transform(texts).toarray()
        else:
            tfidf_features = self.vectorizer.transform(texts).toarray()
        
        # Get sentence embeddings (384-dim vectors from MiniLM) 
        embeddings = self.sentence_model.encode(texts, show_progress_bar=False)
        
        # Combine features
        features = np.hstack([tfidf_features, embeddings])
        
        return features
    
    def train(self, training_data: pd.DataFrame):
        """
        Train the truth prediction model
        
        Args:
            training_data: DataFrame with 'text' and 'label' columns
        """
        print("\n" + "="*60)
        print("🤖 TRAINING TRUTH SCORER MODEL")
        print("="*60)
        
        # Check if required columns exist
        if 'text' not in training_data.columns:
            raise ValueError("Training data must contain 'text' column")
        
        if 'label' not in training_data.columns:
            raise ValueError("Training data must contain 'label' column")
        
        # Extract features
        print("📊 Extracting features from training data...")
        X = self.extract_features(training_data['text'].tolist())
        y = training_data['label'].values
        
        # Convert labels to binary if they're floats
        if y.dtype == float:
            y = (y >= 0.5).astype(int)
        
        print(f"   Feature dimension: {X.shape[1]}")
        print(f"   Training samples: {len(y)}")
        print(f"   True statements: {sum(y)}")
        print(f"   False statements: {len(y) - sum(y)}")
        
        # Check if we have both classes
        if len(np.unique(y)) < 2:
            print("⚠️ Warning: Only one class present in training data!")
            self.is_trained = False
            return {'accuracy': 0, 'error': 'Only one class in training data'}
        
        # Split for validation
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train ensemble of models
        print("\n🏋️ Training ensemble model...")
        
        # Random Forest
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        rf_score = rf.score(X_val, y_val)
        
        # Gradient Boosting
        gb = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        gb.fit(X_train, y_train)
        gb_score = gb.score(X_val, y_val)
        
        # Logistic Regression
        lr = LogisticRegression(
            max_iter=1000,
            random_state=42,
            C=1.0
        )
        lr.fit(X_train, y_train)
        lr_score = lr.score(X_val, y_val)
        
        print(f"\n📈 Model Validation Accuracies:")
        print(f"   Random Forest: {rf_score:.3f}")
        print(f"   Gradient Boosting: {gb_score:.3f}")
        print(f"   Logistic Regression: {lr_score:.3f}")
        
        # Use Random Forest as primary (best for text classification)
        self.model = rf
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X, y, cv=5)
        print(f"\n📊 Cross-validation scores: {cv_scores}")
        print(f"   Mean CV accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
        
        # Final evaluation
        y_pred = self.model.predict(X_val)
        print(f"\n📋 Detailed Classification Report:")
        print(classification_report(y_val, y_pred, target_names=['False', 'True']))
        
        self.is_trained = True
        self._save_model()
        
        return {
            'accuracy': cv_scores.mean(),
            'rf_accuracy': rf_score,
            'gb_accuracy': gb_score,
            'lr_accuracy': lr_score
        }
    
    def predict_truth_score(self, claim: str) -> Dict:
        """
        Predict truthfulness score for a claim
        
        Args:
            claim: The statement to evaluate
        
        Returns:
            Dict with score (0-100) and confidence
        """
        if not self.is_trained or self.model is None:
            # Return default scores if model not trained
            return {
                'score': 50,
                'confidence': 'Low',
                'probability': 0.5,
                'interpretation': 'Model not trained yet. Run training first.'
            }
        
        # Extract features for the claim
        features = self.extract_features([claim])
        
        # Get prediction probability
        proba = self.model.predict_proba(features)[0]
        
        # Probability of being TRUE (class 1)
        truth_probability = proba[1] if len(proba) > 1 else proba[0]
        
        # Convert to 0-100 score
        truth_score = truth_probability * 100
        
        # Determine confidence level
        if truth_probability > 0.8 or truth_probability < 0.2:
            confidence = "High"
        elif truth_probability > 0.6 or truth_probability < 0.4:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        # Interpret the score
        if truth_score >= 80:
            interpretation = "Very likely TRUE"
        elif truth_score >= 60:
            interpretation = "Likely TRUE"
        elif truth_score >= 40:
            interpretation = "Uncertain / Mixed evidence"
        elif truth_score >= 20:
            interpretation = "Likely FALSE"
        else:
            interpretation = "Very likely FALSE"
        
        return {
            'score': round(truth_score, 1),
            'confidence': confidence,
            'probability': truth_probability,
            'interpretation': interpretation
        }
    
    def batch_predict(self, claims: List[str]) -> List[Dict]:
        """Predict truth scores for multiple claims"""
        return [self.predict_truth_score(claim) for claim in claims]


# Pre-trained word vectors for similarity (lightweight alternative)
class ClaimSimilarity:
    """Find similar claims using semantic similarity"""
    
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')  # 384-dim embeddings 
        self.known_claims = []
        self.known_embeddings = []
    
    def add_known_claim(self, claim: str, verdict: str, score: float):
        """Add a verified claim to the knowledge base"""
        embedding = self.model.encode([claim])[0]
        self.known_claims.append({
            'claim': claim,
            'verdict': verdict,
            'score': score
        })
        self.known_embeddings.append(embedding)
    
    def find_similar(self, claim: str, top_k: int = 3) -> List[Dict]:
        """Find similar claims in knowledge base"""
        if not self.known_claims:
            return []
        
        # Get embedding for the new claim
        claim_embedding = self.model.encode([claim])[0]
        
        # Calculate cosine similarity
        similarities = []
        for i, known_emb in enumerate(self.known_embeddings):
            similarity = np.dot(claim_embedding, known_emb) / (
                np.linalg.norm(claim_embedding) * np.linalg.norm(known_emb)
            )
            similarities.append((i, similarity))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Return top matches
        results = []
        for idx, sim in similarities[:top_k]:
            if sim > 0.5:  # Only return if reasonably similar
                results.append({
                    'claim': self.known_claims[idx]['claim'],
                    'verdict': self.known_claims[idx]['verdict'],
                    'score': self.known_claims[idx]['score'],
                    'similarity': round(sim, 3)
                })
        
        return results