"""
Streamlit Frontend for Fact Checker
Provides web interface for users to check claims
"""

import streamlit as st
import sys
import os
import pandas as pd
from datetime import datetime

# Add backend to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.fact_checker import get_fact_checker

# Page configuration
st.set_page_config(
    page_title="Fact Checker AI | Verify Claims with ML",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .truth-score-container {
        text-align: center;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
    }
    .truth-high {
        background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
    }
    .truth-medium {
        background: linear-gradient(135deg, #ffe259 0%, #ffa751 100%);
    }
    .truth-low {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    }
    .verdict-box {
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .verdict-true {
        background-color: #28a745;
        color: white;
    }
    .verdict-false {
        background-color: #dc3545;
        color: white;
    }
    .verdict-uncertain {
        background-color: #ffc107;
        color: #333;
    }
    .article-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        border-left: 4px solid #667eea;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        width: 100%;
    }
    .stTextArea textarea {
        font-size: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'fact_checker' not in st.session_state:
    with st.spinner("🔄 Loading AI models and training data..."):
        st.session_state.fact_checker = get_fact_checker()
        st.session_state.history = []

# Header
st.markdown("""
<div class="main-header">
    <h1>🔍 AI Fact Checker</h1>
    <p style="font-size: 1.2rem;">Powered by Machine Learning + Wikipedia + Google News</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 📊 About")
    st.markdown("""
    This AI-powered fact checker uses:
    - **Machine Learning** trained on Wikipedia and news articles
    - **Semantic search** to find relevant sources
    - **Truth scoring** from 0-100%
    
    **How it works:**
    1. Enter any claim or statement
    2. AI analyzes the text
    3. Searches Wikipedia for evidence
    4. Provides truth score + background
    """)
    
    st.markdown("---")
    st.markdown("### 📈 Model Stats")
    
    # Display model status
    if st.session_state.fact_checker.truth_scorer.is_trained:
        st.success("✅ Model trained and ready")
        st.caption("Trained on Wikipedia + News + Verified claims")
    else:
        st.warning("⚠️ Training model on first query")
    
    st.markdown("---")
    st.markdown("### 💡 Examples to Try")
    examples = [
        "Humans only use 10% of their brain",
        "The Great Wall of China is visible from space",
        "Marie Curie's notebooks are still radioactive",
        "Napoleon Bonaparte was extremely short",
        "Water boils at 100 degrees Celsius at sea level",
        "Vaccines cause autism"
    ]
    
    for ex in examples:
        if st.button(f"📝 {ex[:40]}...", key=ex):
            st.session_state.example_query = ex
            st.rerun()

# Main input area
st.markdown("### 📝 Enter your claim or statement")
st.markdown("Type anything you want to verify - from news headlines to common beliefs.")

user_query = st.text_area(
    "",
    placeholder="Example: 'Drinking cold water after eating is dangerous' or 'The Earth is flat'",
    height=100,
    key="query_input"
)

# If example was clicked, fill the text area
if 'example_query' in st.session_state:
    user_query = st.session_state.example_query
    del st.session_state.example_query

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    check_button = st.button("🔍 FACT CHECK", use_container_width=True, type="primary")

# Process fact check
if check_button and user_query:
    with st.spinner("🔍 Analyzing claim, searching Wikipedia, computing truth score..."):
        result = st.session_state.fact_checker.check_claim(user_query)
        
        # Save to history
        st.session_state.history.insert(0, {
            'query': user_query,
            'score': result['truth_score'],
            'verdict': result['verdict'],
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M")
        })
        
        # Display results
        st.markdown("---")
        
        # Truth Score with gauge-like display
        st.markdown("### 🎯 Truth Score")
        
        score = result['truth_score']
        if score >= 70:
            score_class = "truth-high"
        elif score >= 40:
            score_class = "truth-medium"
        else:
            score_class = "truth-low"
        
        # Create columns for score and verdict
        col_score, col_verdict = st.columns([1, 1])
        
        with col_score:
            st.markdown(f"""
            <div class="truth-score-container {score_class}">
                <h1 style="font-size: 4rem; margin: 0;">{score:.0f}%</h1>
                <p style="margin: 0;">Truth Likelihood</p>
                <small>Confidence: {result['confidence']}</small>
            </div>
            """, unsafe_allow_html=True)
        
        with col_verdict:
            verdict_class = "verdict-true" if "TRUE" in result['verdict'] else "verdict-false" if "FALSE" in result['verdict'] else "verdict-uncertain"
            st.markdown(f"""
            <div class="verdict-box {verdict_class}">
                {result['verdict_emoji']} {result['verdict']}
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f"**Interpretation:** {result['interpretation']}")
        
        # Explanation
        st.markdown("### 💬 Explanation")
        st.info(result['explanation'])
        
        # Two-column layout for articles and news
        col_articles, col_news = st.columns(2)
        
        with col_articles:
            st.markdown("### 📚 Wikipedia Background Articles")
            if result['background_articles']:
                for article in result['background_articles']:
                    with st.expander(f"📖 {article['title']}"):
                        st.markdown(f"**Summary:** {article['summary']}")
                        st.markdown(f"[🔗 Read full article on Wikipedia]({article['url']})")
            else:
                st.info("No Wikipedia articles found for this specific query. Try rephrasing.")
        
        
        # Background paragraph
        st.markdown("### 📄 Background Summary")
        st.markdown(f"""
        <div class="article-card">
            {result['background_paragraph']}
        </div>
        """, unsafe_allow_html=True)
        
        # Similar claims (if any)
        if result['similar_claims']:
            st.markdown("### 🔗 Similar Claims in Database")
            for similar in result['similar_claims']:
                st.markdown(f"""
                <div class="article-card">
                    <strong>Similar claim:</strong> "{similar['claim'][:100]}..."<br>
                    <strong>Previous verdict:</strong> {similar['verdict']}<br>
                    <strong>Similarity score:</strong> {similar['similarity'] * 100:.0f}%
                </div>
                """, unsafe_allow_html=True)
        
        # Technical details expander
        with st.expander("🔬 Technical Details"):
            st.markdown(f"""
            - **ML Probability:** {result['ml_probability']:.3f}
            - **Confidence Level:** {result['confidence']}
            - **Number of Wikipedia Sources:** {len(result['background_articles'])}
            - **Number of News Sources:** {len(result['news_context'])}
            """)
        
        st.success("✅ Fact check complete! The result has been saved to your history.")

elif check_button and not user_query:
    st.warning("⚠️ Please enter a claim or statement to fact check.")

# History section
if st.session_state.history:
    st.markdown("---")
    st.markdown("### 📜 Recent Fact Checks")
    
    history_df = pd.DataFrame(st.session_state.history[:5])
    for _, row in history_df.iterrows():
        emoji = "✅" if "TRUE" in row['verdict'] else "❌" if "FALSE" in row['verdict'] else "⚠️"
        st.markdown(f"- {emoji} **{row['score']:.0f}%** - {row['query'][:80]}... *({row['timestamp']})*")

# Footer
st.markdown("---")
st.caption("""
**Disclaimer:** This tool uses machine learning trained on Wikipedia and news articles. 
While generally accurate, it may not be 100% perfect. Always verify critical information from multiple sources.
""")