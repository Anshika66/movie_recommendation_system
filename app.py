# app.py
import streamlit as st
import pandas as pd
import pickle
import numpy as np
import os

# Set page configuration
st.set_page_config(
    page_title="Movie Recommender Pro+",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with improved colors for visibility
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .movie-card {
        padding: 1.5rem;
        border-radius: 10px;
        background-color: #A0E7E5; /* Sky Blue background - Light color */
        margin: 1rem 0;
        border-left: 5px solid #FF6347; /* Tomato red border */
        color: #2F4F4F; /* Dark Slate Gray text for contrast */
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .movie-card h4 {
        color: #B22222; /* Firebrick red for movie titles */
        font-size: 1.3rem;
        margin-bottom: 0.5rem;
        font-weight: bold;
    }
    .movie-card p {
        color: #2F4F4F; /* Dark Slate Gray for similarity score */
        margin: 0;
        font-size: 1.1rem;
        font-weight: bold;
    }
    .enhanced-card {
        padding: 1.5rem;
        border-radius: 10px;
        background-color: #4169E1; /* Royal Blue */
        margin: 1rem 0;
        border-left: 5px solid #FFD700; /* Gold border */
        color: white;
    }
    .recommendation-header {
        color: #FF4500; /* Orange Red color */
        font-size: 1.8rem;
        margin-top: 2rem;
        margin-bottom: 1rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(135deg, #FF4500, #FF6347);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .stats-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .stats-card h3 {
        color: #FFFFFF;
        font-size: 1.1rem;
        margin-bottom: 0.5rem;
    }
    .stats-card h2 {
        color: #FFD700;
        font-size: 2rem;
        font-weight: bold;
    }
    .success-box {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        border-left: 5px solid #28a745;
        margin: 1rem 0;
        font-weight: bold;
    }
    .warning-box {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 5px;
        border-left: 5px solid #ffc107;
        margin: 1rem 0;
        font-weight: bold;
    }
    .error-box {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 5px;
        border-left: 5px solid #dc3545;
        margin: 1rem 0;
        font-weight: bold;
    }
    .stButton button {
        background-color: #FF6347;
        color: white;
        font-weight: bold;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
    }
    .stButton button:hover {
        background-color: #FF4500;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for navigation
if 'current_page' not in st.session_state:
    st.session_state.current_page = "🏠 Dashboard"

# Initialize advanced modules with safe fallbacks
ADVANCED_MODULES_LOADED = False

try:
    # Try to import advanced modules
    from modules.advanced_recommender import get_enhanced_recommendations
    from modules.movie_analyzer import analyze_movies, get_genre_analysis

    ADVANCED_MODULES_LOADED = True
except ImportError:
    # Define fallback functions if modules can't be loaded
    def get_enhanced_recommendations(_movie_title, _movies_df, _similarity_matrix, _top_n=5):
        """Fallback function for enhanced recommendations"""
        return []


    def analyze_movies(_movies_df):
        """Fallback function for movie analysis"""
        return {"total_movies": 0}


    def get_genre_analysis(_movies_df):
        """Fallback function for genre analysis"""
        return {}


@st.cache_data
def load_data():
    """Load movie data with comprehensive error handling"""
    try:
        # Check if required files exist
        required_files = ['movies.pkl', 'similarity.pkl', 'movie_dict.pkl']
        missing_files = []

        for file in required_files:
            if not os.path.exists(file):
                missing_files.append(file)

        if missing_files:
            st.error(f"Missing required files: {', '.join(missing_files)}")
            return pd.DataFrame(), np.array([]), {}

        # Load movies data
        with open('movies.pkl', 'rb') as file:
            movies_df = pickle.load(file)

        # Load similarity matrix
        with open('similarity.pkl', 'rb') as file:
            similarity = pickle.load(file)

        # Load movie dictionary
        with open('movie_dict.pkl', 'rb') as file:
            movie_dict = pickle.load(file)

        # Validate loaded data
        if len(movies_df) == 0:
            st.warning("Movies dataframe is empty")
        if similarity.size == 0:
            st.warning("Similarity matrix is empty")
        if len(movie_dict) == 0:
            st.warning("Movie dictionary is empty")

        return movies_df, similarity, movie_dict

    except (FileNotFoundError, pickle.PickleError, EOFError) as error:
        st.error(f"Error loading data: {str(error)}")
        # Return safe empty data structures
        return pd.DataFrame(), np.array([]), {}


def get_movie_index(movie_title, movie_dict, movies_df):
    """Safely extract movie index from movie_dict with multiple fallback methods"""
    try:
        # Method 1: Direct lookup in movie_dict
        if movie_title in movie_dict:
            value = movie_dict[movie_title]

            # Handle different possible structures
            if isinstance(value, (int, np.integer)):
                return int(value)
            elif isinstance(value, dict):
                # If it's a dictionary, look for common index keys
                for key in ['index', 'idx', 'movie_id', 'id']:
                    if key in value and isinstance(value[key], (int, np.integer)):
                        return int(value[key])
                # If no common key found, return first value that's an integer
                for val in value.values():
                    if isinstance(val, (int, np.integer)):
                        return int(val)
            elif isinstance(value, (list, tuple)) and len(value) > 0:
                # If it's a list/tuple, try to use first element
                if isinstance(value[0], (int, np.integer)):
                    return int(value[0])

        # Method 2: Search in dataframe title column
        if 'title' in movies_df.columns:
            matches = movies_df[movies_df['title'] == movie_title]
            if len(matches) > 0:
                return matches.index[0]

        # Method 3: Case-insensitive search
        if 'title' in movies_df.columns:
            matches = movies_df[movies_df['title'].str.lower() == movie_title.lower()]
            if len(matches) > 0:
                return matches.index[0]

        # Method 4: Partial match search
        if 'title' in movies_df.columns:
            matches = movies_df[movies_df['title'].str.contains(movie_title, case=False, na=False)]
            if len(matches) > 0:
                return matches.index[0]

        return None

    except Exception as e:
        st.error(f"Error getting movie index: {e}")
        return None


def recommend(movie_title, movies_df, similarity, movie_dict, n_recommendations=5):
    """Get movie recommendations with robust error handling and debugging"""
    try:
        # Debug info
        debug_info = {
            'movie_found': False,
            'index_used': None,
            'similarity_scores_count': 0,
            'recommendations_found': 0
        }

        # Get movie index using multiple methods
        movie_idx = get_movie_index(movie_title, movie_dict, movies_df)

        if movie_idx is None:
            st.error(f"❌ Movie '{movie_title}' not found in database")
            return []

        debug_info['movie_found'] = True
        debug_info['index_used'] = movie_idx

        # Validate index bounds
        if movie_idx >= len(movies_df):
            st.error(f"❌ Movie index {movie_idx} out of bounds (total movies: {len(movies_df)})")
            return []

        if movie_idx >= similarity.shape[0]:
            st.error(f"❌ Movie index {movie_idx} out of similarity matrix bounds (matrix size: {similarity.shape[0]})")
            return []

        # Get similarity scores for this movie
        similarity_scores = similarity[movie_idx]

        if hasattr(similarity_scores, 'shape'):
            debug_info['similarity_scores_count'] = similarity_scores.shape[0]
        else:
            debug_info['similarity_scores_count'] = len(similarity_scores)

        # Create list of (index, score) pairs
        score_pairs = list(enumerate(similarity_scores))

        # Sort by similarity score (descending)
        score_pairs = sorted(score_pairs, key=lambda x: x[1], reverse=True)

        # Get top recommendations (excluding the movie itself)
        recommendations = []
        count = 0

        for movie_index, score in score_pairs:
            # Skip the movie itself and invalid indices
            if movie_index == movie_idx or movie_index >= len(movies_df):
                continue

            # Get movie title
            if movie_index < len(movies_df):
                recommended_movie = movies_df.iloc[movie_index]['title']
                similarity_percent = round(score * 100, 1)

                # Only add if similarity is reasonable (avoid zero scores)
                if similarity_percent > 0.1:  # Minimum 0.1% similarity
                    recommendations.append((recommended_movie, similarity_percent))
                    count += 1

                    if count >= n_recommendations:
                        break

        debug_info['recommendations_found'] = len(recommendations)

        # Show debug info if no recommendations found
        if len(recommendations) == 0:
            st.warning(f"🔍 Debug Info: {debug_info}")
            st.info("💡 Try selecting a different movie or check your data files")

        return recommendations

    except Exception as error:
        st.error(f"❌ Recommendation error: {str(error)}")
        return []


def get_movie_titles(movies_df):
    """Safely extract movie titles from dataframe"""
    try:
        if 'title' in movies_df.columns:
            # Filter out any non-string values and return actual movie titles
            titles = movies_df['title'].tolist()
            # Return only string titles, filter out column names or other metadata
            movie_titles = [title for title in titles if
                            isinstance(title, str) and title not in ['movie_id', 'title', 'tags', 'genres']]
            return movie_titles
        return []
    except (AttributeError, KeyError):
        return []


def show_dashboard(movies_df, similarity, movie_dict):
    """Display the dashboard section"""
    st.subheader("📈 System Overview")

    # Stats cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        total_movies = len(movies_df) if hasattr(movies_df, '__len__') else 0
        st.markdown(f'''
        <div class="stats-card">
            <h3>🎭 Total Movies</h3>
            <h2>{total_movies}</h2>
        </div>
        ''', unsafe_allow_html=True)

    with col2:
        sim_shape = f"{similarity.shape[0]}×{similarity.shape[1]}" if similarity.size > 0 else "N/A"
        st.markdown(f'''
        <div class="stats-card">
            <h3>📊 Similarity Matrix</h3>
            <h2>{sim_shape}</h2>
        </div>
        ''', unsafe_allow_html=True)

    with col3:
        movie_titles = get_movie_titles(movies_df)
        unique_titles = len(movie_titles) if movie_titles else 0
        st.markdown(f'''
        <div class="stats-card">
            <h3>🎬 Available Titles</h3>
            <h2>{unique_titles}</h2>
        </div>
        ''', unsafe_allow_html=True)

    with col4:
        status = "✅ Advanced" if ADVANCED_MODULES_LOADED else "🟡 Basic"
        st.markdown(f'''
        <div class="stats-card">
            <h3>⚡ System Mode</h3>
            <h2>{status}</h2>
        </div>
        ''', unsafe_allow_html=True)

    # Quick actions
    st.subheader("🚀 Quick Actions")
    col1, col2 = st.columns(2)

    with col1:
        if st.button("🎬 Try Recommendations", use_container_width=True):
            st.session_state.current_page = "🎬 Basic Recommendations"
            st.rerun()

    with col2:
        if st.button("📊 View Analytics", use_container_width=True):
            st.session_state.current_page = "📊 Analytics"
            st.rerun()

    # Sample data preview - Show actual movie titles
    if len(movies_df) > 0:
        st.subheader("📋 Sample Movies")
        movie_titles = get_movie_titles(movies_df)
        if movie_titles:
            # Display first 10 actual movie titles
            sample_movies = movie_titles[:10]
            for i, title in enumerate(sample_movies, 1):
                st.write(f"{i}. {title}")
        else:
            st.info("No movie titles available in the dataset")


def show_recommendations(movies_df, similarity, movie_dict):
    """Display the recommendations section"""
    st.subheader("🎯 Basic Movie Recommendations")

    if len(movies_df) > 0 and len(movie_dict) > 0:
        # Get available movie titles (actual movie names, not column names)
        movie_titles = get_movie_titles(movies_df)

        if not movie_titles:
            st.error("❌ No movie titles found in the dataset.")
            return

        col1, col2 = st.columns([2, 1])

        with col1:
            selected_movie = st.selectbox(
                "Choose your movie:",
                movie_titles,
                index=0
            )

        with col2:
            n_recs = st.slider("Number of recommendations:", 3, 10, 5)

        if selected_movie and st.button("Get Recommendations", type="primary", use_container_width=True):
            with st.spinner("🔍 Finding similar movies..."):
                recommendations = recommend(selected_movie, movies_df, similarity, movie_dict, n_recs)

            if recommendations:
                st.markdown(
                    f'<div class="recommendation-header">🎯 Top {len(recommendations)} Recommendations for "{selected_movie}":</div>',
                    unsafe_allow_html=True)

                for i, (movie, score) in enumerate(recommendations, 1):
                    st.markdown(f'''
                    <div class="movie-card">
                        <h4>{i}. {movie}</h4>
                        <p><strong>Similarity Score:</strong> {score}%</p>
                    </div>
                    ''', unsafe_allow_html=True)
            else:
                st.warning("⚠️ No recommendations found. Please try another movie.")

                # Show popular movies as fallback
                st.info("🎬 Try these popular movies instead:")
                popular_movies = movie_titles[:5]
                for movie in popular_movies:
                    if st.button(f"Try '{movie}'", key=movie):
                        st.session_state.selected_movie = movie
                        st.rerun()
    else:
        st.error("❌ Movie data not available. Please check if data files are loaded correctly.")


def show_analytics(movies_df, movie_dict):
    """Display the analytics section"""
    st.subheader("📊 Movie Database Analytics")

    if len(movies_df) > 0:
        # Basic stats
        col1, col2 = st.columns(2)

        with col1:
            st.write("**📈 Dataset Overview**")
            st.write(f"- **Total Movies:** {len(movies_df)}")
            st.write(f"- **Data Shape:** {movies_df.shape}")
            st.write(f"- **Available Columns:** {', '.join(movies_df.columns.tolist())}")

            movie_titles = get_movie_titles(movies_df)
            if movie_titles:
                st.write(f"- **Sample Titles:** {', '.join(movie_titles[:3])}")

        with col2:
            st.write("**🔍 Data Preview**")
            # Show actual movie data
            if 'title' in movies_df.columns:
                display_df = movies_df[['title']].head(10)
                st.dataframe(display_df, use_container_width=True)
            else:
                st.info("No displayable columns available")

    else:
        st.warning("No data available for analytics.")


def main():
    """Main application function"""
    # Load data first
    movies_df, similarity, movie_dict = load_data()

    # Header
    st.markdown('<div class="main-header">🎬 Movie Recommender Pro+</div>', unsafe_allow_html=True)

    # System status
    if ADVANCED_MODULES_LOADED:
        st.markdown('<div class="success-box">✅ All advanced modules loaded successfully!</div>',
                    unsafe_allow_html=True)
    else:
        st.warning("⚠️ Running in basic mode - Advanced features limited")

    # Sidebar navigation
    st.sidebar.title("🎯 Navigation")
    app_mode = st.sidebar.radio("Choose Mode",
                                ["🏠 Dashboard", "🎬 Basic Recommendations", "📊 Analytics"],
                                index=["🏠 Dashboard", "🎬 Basic Recommendations", "📊 Analytics"].index(
                                    st.session_state.current_page))

    # Update session state based on sidebar selection
    if app_mode != st.session_state.current_page:
        st.session_state.current_page = app_mode
        st.rerun()

    # Display the appropriate section based on current page
    if st.session_state.current_page == "🏠 Dashboard":
        show_dashboard(movies_df, similarity, movie_dict)
    elif st.session_state.current_page == "🎬 Basic Recommendations":
        show_recommendations(movies_df, similarity, movie_dict)
    elif st.session_state.current_page == "📊 Analytics":
        show_analytics(movies_df, movie_dict)

    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "**Movie Recommender Pro+** • Built with Streamlit • "
        "🎬 Discover your next favorite movie!"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()