import streamlit as st
import pandas as pd
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.pipeline import pipeline

st.set_page_config(
    page_title="Review Intelligence",
    page_icon="🛍️",
    layout="wide"
)

# Custom CSS for aesthetics
st.markdown("""
<style>
    .main {
        background-color: #f9f9f9;
        font-family: 'Inter', sans-serif;
    }
    .stButton>button {
        background-color: #ff9900;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        border: none;
    }
    .stButton>button:hover {
        background-color: #e68a00;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    h1, h2, h3 {
        color: #232f3e;
    }
</style>
""", unsafe_allow_html=True)

def main():
    col1, col2 = st.columns([1, 4])
    
    with col1:
        st.image("https://img.icons8.com/color/96/000000/amazon.png", width=80)
    with col2:
        st.title("Ecommerce Review Intelligence")
        st.markdown("**AI-Powered Pairwise Ranking & Sentiment Analysis system**")

    st.divider()

    # Sidebar
    st.sidebar.header("⚙️ Controls")
    load_demo = st.sidebar.button("Load Sample Reviews")
    
    # Input Section
    st.subheader("📝 Input Reviews")
    
    # Session state for reviews
    if 'reviews' not in st.session_state:
        st.session_state.reviews = []
        
    if load_demo:
        st.session_state.reviews = [
            {"review_id": "r1", "review_text": "Absolutely fantastic! The build quality is premium and it works perfectly out of the box. Highly recommended.", "total_votes": 50, "helpful_votes": 45},
            {"review_id": "r2", "review_text": "It's okay. I expected better but it does the job.", "total_votes": 10, "helpful_votes": 2},
            {"review_id": "r3", "review_text": "DO NOT BUY! Total waste of money. It broke in two days and customer service is non-existent.", "total_votes": 100, "helpful_votes": 80},
            {"review_id": "r4", "review_text": "Bad product.", "total_votes": 2, "helpful_votes": 0},
            {"review_id": "r5", "review_text": "asdf jkl qoieurop", "total_votes": 0, "helpful_votes": 0}
        ]

    # Input Form
    with st.form("review_form"):
        col_txt, col_votes = st.columns([3, 1])
        with col_txt:
            new_text = st.text_area("Review Text", placeholder="Type a review...")
        with col_votes:
            new_votes = st.number_input("Total Votes", min_value=0, value=0)
            new_helpful = st.number_input("Helpful Votes", min_value=0, value=0)
            
        add_btn = st.form_submit_button("Add Review")
        
        if add_btn and new_text:
            st.session_state.reviews.append({
                "review_id": f"new_{len(st.session_state.reviews)}",
                "review_text": new_text,
                "total_votes": new_votes,
                "helpful_votes": new_helpful
            })
            st.rerun()

    # Display Current Reviews
    if st.session_state.reviews:
        st.write(f"**Current Buffer: {len(st.session_state.reviews)} reviews**")
        df_input = pd.DataFrame(st.session_state.reviews)
        st.dataframe(df_input[['review_text', 'helpful_votes', 'total_votes']], use_container_width=True)
        
        if st.button("🚀 Rank Reviews", type="primary"):
            with st.spinner("Analyzing with Pairwise LTR Model..."):
                try:
                    # Run Pipeline
                    results = pipeline.rank_reviews(st.session_state.reviews)
                    
                    # Display Results
                    st.divider()
                    st.subheader("🏆 Ranking Results")
                    
                    # Top Result Highlight
                    if results:
                        top_review = results[0]
                        st.success(f"**Top Ranked Review** (Score: {top_review.get('ranking_score', 0):.4f})")
                        st.markdown(f"> *{top_review['review_text']}*")
                    
                    # Detailed Table
                    res_df = pd.DataFrame(results)
                    # Formatting
                    res_df['ranking_score'] = res_df['ranking_score'].apply(lambda x: f"{x:.4f}")
                    
                    # Color highlighting for simple table
                    st.dataframe(
                        res_df[['ranking_score', 'review_text', 'helpful_votes', 'total_votes', 'is_gibberish']], 
                        use_container_width=True,
                        column_config={
                            "ranking_score": st.column_config.ProgressColumn(
                                "Relevance Score",
                                help="AI-predicted helpfulness score",
                                format="%s",
                                min_value=0,
                                max_value=1,
                            ),
                        }
                    )
                    
                    # Analysis Charts
                    st.subheader("📊 Analysis")
                    c1, c2 = st.columns(2)
                    with c1:
                        st.bar_chart(res_df.set_index('review_text')['ranking_score'])
                        
                except Exception as e:
                    st.error(f"Error: {e}")
                    
        if st.button("Clear All"):
            st.session_state.reviews = []
            st.rerun()

if __name__ == "__main__":
    main()
