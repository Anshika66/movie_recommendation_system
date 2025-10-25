import streamlit as st


class UserInterface:
    @staticmethod
    def create_movie_card(movie, index, show_rank=True):
        """Create a beautiful movie card"""
        if show_rank:
            rank_html = f"<div class='rank-badge'>{index + 1}</div>"
        else:
            rank_html = ""

        # Extract genres from tags if available, otherwise use default
        tags = movie.get('tags', '')
        genres = UserInterface._extract_genres_from_tags(tags) if tags else "Unknown"

        card_html = f"""
        <div class="movie-card">
            {rank_html}
            <div class="recommendation-item">{movie['title']}</div>
            <div style='color: #FFD700; font-size: 1rem; margin: 5px 0;'>
                ⭐ Similarity: {movie.get('similarity_score', 'N/A')}%
            </div>
            <div style='color: #4ECDC4; font-size: 0.9rem; margin: 5px 0;'>
                {genres}
            </div>
            <div style='color: #888; font-size: 0.8rem; line-height: 1.3; max-height: 60px; overflow: hidden;'>
                {tags[:100]}{'...' if len(str(tags)) > 100 else ''}
            </div>
        </div>
        """
        return card_html

    @staticmethod
    def _extract_genres_from_tags(tags):
        """Extract genre hints from tags content"""
        if not isinstance(tags, str):
            return "Various genres"

        tags_lower = tags.lower()
        found_genres = []

        genre_keywords = {
            'Action': ['action', 'fight', 'battle', 'adventure'],
            'Comedy': ['comedy', 'funny', 'humor'],
            'Drama': ['drama', 'emotional'],
            'Romance': ['romance', 'love'],
            'Sci-Fi': ['sci-fi', 'space', 'alien'],
            'Thriller': ['thriller', 'suspense'],
            'Fantasy': ['fantasy', 'magic'],
            'Horror': ['horror', 'scary']
        }

        for genre, keywords in genre_keywords.items():
            if any(keyword in tags_lower for keyword in keywords):
                found_genres.append(genre)

        return ", ".join(found_genres[:3]) if found_genres else "Various genres"

    @staticmethod
    def create_feature_buttons():
        """Create interactive feature buttons matching app functionality"""
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            basic_rec = st.button("🎬 Basic Recs", use_container_width=True,
                                  help="Get basic similarity-based recommendations")
        with col2:
            enhanced_rec = st.button("🚀 Enhanced", use_container_width=True,
                                     help="AI-powered enhanced recommendations")
        with col3:
            genre_rec = st.button("🎭 By Tags", use_container_width=True,
                                  help="Browse movies by content tags")
        with col4:
            analytics = st.button("📊 Analytics", use_container_width=True,
                                  help="View dataset analytics and insights")

        return basic_rec, enhanced_rec, genre_rec, analytics

    @staticmethod
    def create_analytics_cards(stats):
        """Create analytics display cards"""
        if not stats:
            return

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Movies", stats.get('total_movies', 0))
        with col2:
            st.metric("Unique Genres", stats.get('total_genres_found', 0))
        with col3:
            avg_title_len = stats.get('title_analysis', {}).get('average_title_length', 0)
            st.metric("Avg Title Length", f"{avg_title_len} chars")
        with col4:
            unique_words = stats.get('tags_analysis', {}).get('total_unique_words', 0)
            st.metric("Unique Words", unique_words)

    @staticmethod
    def create_recommendation_header(movie_title, count, enhanced=False):
        """Create styled recommendation header"""
        if enhanced:
            emoji = "🤖"
            title = "AI Recommendations"
            color = "#FF6B6B"
        else:
            emoji = "🎯"
            title = "Similar Movies"
            color = "#4ECDC4"

        st.markdown(f"""
        <div style='background: linear-gradient(135deg, {color}20, {color}40); 
                    padding: 1.5rem; 
                    border-radius: 10px; 
                    border-left: 5px solid {color};
                    margin: 1rem 0;'>
            <h3 style='color: {color}; margin: 0;'>
                {emoji} Top {count} {title} for "{movie_title}"
            </h3>
        </div>
        """, unsafe_allow_html=True)

    @staticmethod
    def create_movie_grid(recommendations, columns=3):
        """Display recommendations in a grid layout"""
        cols = st.columns(columns)

        for idx, (movie, score) in enumerate(recommendations):
            with cols[idx % columns]:
                card_data = {
                    'title': movie,
                    'similarity_score': score,
                    'tags': f"Similarity score: {score}% - Based on content analysis"
                }

                card_html = UserInterface.create_movie_card(card_data, idx)
                st.markdown(card_html, unsafe_allow_html=True)

    @staticmethod
    def create_enhanced_recommendation_display(enhanced_recommendations):
        """Display enhanced recommendations with reasoning"""
        for movie, score, reasoning in enhanced_recommendations:
            with st.container():
                col1, col2 = st.columns([3, 1])

                with col1:
                    st.markdown(f"**🎬 {movie}**")
                    st.markdown(f"*{reasoning}*")

                with col2:
                    st.metric("Confidence", f"{score}%")

                st.markdown("---")

    @staticmethod
    def create_navigation_sidebar():
        """Create the main navigation sidebar"""
        st.sidebar.title("🎯 Navigation")
        app_mode = st.sidebar.radio(
            "Choose Mode",
            ["🏠 Dashboard", "🎬 Basic Recommendations", "🚀 Enhanced Features", "📊 Analytics"]
        )
        return app_mode

    @staticmethod
    def create_search_component(movie_titles):
        """Create movie search component"""
        st.subheader("🔍 Find Your Movie")

        col1, col2 = st.columns([3, 1])

        with col1:
            search_query = st.text_input("Search movies...", placeholder="Type movie name...")

        with col2:
            n_recs = st.selectbox("Count", [3, 5, 8, 10], index=1)

        # Filter movies based on search
        filtered_movies = []
        if search_query:
            filtered_movies = [title for title in movie_titles
                               if search_query.lower() in title.lower()]

        return search_query, n_recs, filtered_movies

    @staticmethod
    def create_status_indicator(module_loaded, data_loaded):
        """Create system status indicator"""
        col1, col2 = st.columns(2)

        with col1:
            if module_loaded:
                st.success("✅ Advanced Modules: Loaded")
            else:
                st.warning("⚠️ Advanced Modules: Basic Mode")

        with col2:
            if data_loaded:
                st.success("✅ Movie Data: Loaded")
            else:
                st.error("❌ Movie Data: Missing")