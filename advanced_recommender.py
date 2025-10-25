# modules/advanced_recommender.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re


def get_enhanced_recommendations(movie_title, movies_df, similarity_matrix, top_n=5):
    """
    Get enhanced movie recommendations with reasoning
    """
    try:
        # Check if movie exists in dataframe
        if movie_title not in movies_df['title'].values:
            return []

        # Get movie index
        movie_idx = movies_df[movies_df['title'] == movie_title].index[0]

        # Validate bounds
        if movie_idx >= len(similarity_matrix):
            return []

        # Get similarity scores using the similarity matrix
        similarity_scores = list(enumerate(similarity_matrix[movie_idx]))
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

        # Get top recommendations with reasoning
        recommendations = []
        for i, (movie_index, score) in enumerate(similarity_scores[1:top_n + 1], 1):
            if movie_index < len(movies_df):
                recommended_movie = movies_df.iloc[movie_index]['title']
                similarity_percent = round(score * 100, 1)

                # Generate reasoning based on tags
                reasoning = generate_recommendation_reasoning(movies_df, movie_idx, movie_index)

                recommendations.append((recommended_movie, similarity_percent, reasoning))

        return recommendations

    except (KeyError, IndexError, ValueError) as e:
        print(f"Error in enhanced recommendations: {e}")
        return []


def generate_recommendation_reasoning(movies_df, original_idx, recommended_idx):
    """
    Generate reasoning for why a movie is recommended
    """
    try:
        original_tags = str(movies_df.iloc[original_idx]['tags']).lower()
        recommended_tags = str(movies_df.iloc[recommended_idx]['tags']).lower()

        # Extract common features
        common_features = []

        # Check for common keywords
        original_words = set(re.findall(r'\b\w+\b', original_tags))
        recommended_words = set(re.findall(r'\b\w+\b', recommended_tags))
        common_words = original_words.intersection(recommended_words)

        # Remove common stop words
        stop_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        meaningful_words = common_words - stop_words

        # Take top 3 meaningful common words
        top_words = list(meaningful_words)[:3]
        if top_words:
            common_features.extend(top_words)

        # Generate reasoning text
        if common_features:
            reasons = f"Shared elements: {', '.join(common_features)}"
        else:
            reasons = "Similar content and themes based on our analysis"

        return reasons

    except (KeyError, IndexError, AttributeError):
        return "Similar content and themes based on our analysis"


def analyze_movie_content(tags_text):
    """
    Analyze movie content from tags using TF-IDF for better analysis
    """
    try:
        if not isinstance(tags_text, str):
            return {}

        # Use TF-IDF for content analysis
        vectorizer = TfidfVectorizer(max_features=100, stop_words='english')

        # For single document analysis, we need to fit on a corpus
        sample_corpus = [
            tags_text,
            "action adventure sci-fi fantasy drama comedy romance thriller horror"
        ]

        tfidf_matrix = vectorizer.fit_transform(sample_corpus)
        feature_names = vectorizer.get_feature_names_out()

        # Get top features for this movie
        movie_vector = tfidf_matrix[0]
        feature_scores = zip(feature_names, movie_vector.toarray()[0])
        top_features = sorted(feature_scores, key=lambda x: x[1], reverse=True)[:5]

        analysis = {
            'top_features': [feature for feature, score in top_features if score > 0],
            'feature_count': len([feature for feature, score in top_features if score > 0])
        }

        return analysis

    except (ValueError, AttributeError) as e:
        print(f"Content analysis error: {e}")
        return {}


def get_content_similarity_breakdown(movies_df, movie1_idx, movie2_idx):
    """
    Get detailed breakdown of content similarity between two movies
    """
    try:
        tags1 = str(movies_df.iloc[movie1_idx]['tags'])
        tags2 = str(movies_df.iloc[movie2_idx]['tags'])

        # Use TF-IDF to find common important terms
        vectorizer = TfidfVectorizer(max_features=50, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform([tags1, tags2])

        # Calculate cosine similarity using TF-IDF
        tfidf_similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]

        # Get common important terms
        feature_names = vectorizer.get_feature_names_out()
        movie1_features = set(feature_names[tfidf_matrix[0].toarray()[0] > 0])
        movie2_features = set(feature_names[tfidf_matrix[1].toarray()[0] > 0])
        common_features = movie1_features.intersection(movie2_features)

        breakdown = {
            'tfidf_similarity': round(tfidf_similarity * 100, 1),
            'common_important_terms': list(common_features)[:5],
            'shared_term_count': len(common_features)
        }

        return breakdown

    except (ValueError, AttributeError, IndexError) as e:
        print(f"Similarity breakdown error: {e}")
        return {}


def get_movie_metadata_analysis(movies_df, movie_idx):
    """
    Analyze movie metadata and extract key information
    """
    try:
        tags = str(movies_df.iloc[movie_idx]['tags'])
        title = str(movies_df.iloc[movie_idx]['title'])

        # Use pandas for data analysis - actually use the Series
        tags_series = pd.Series([tags])
        tags_analysis = {
            'mean_length': tags_series.str.len().mean(),
            'word_count_stats': {
                'mean': tags_series.str.split().str.len().mean(),
                'max': tags_series.str.split().str.len().max(),
                'min': tags_series.str.split().str.len().min()
            }
        }

        analysis = {
            'title_length': len(title),
            'tags_length': len(tags),
            'word_count': len(tags.split()),
            'unique_words': len(set(tags.lower().split())),
            'has_director': 'director' in tags.lower(),
            'has_actor': any(actor in tags.lower() for actor in ['actor', 'actress', 'star']),
            'genre_hints': extract_genre_hints(tags),
            'tags_analysis': tags_analysis  # Include the pandas analysis
        }

        return analysis

    except (KeyError, IndexError, AttributeError) as e:
        print(f"Metadata analysis error: {e}")
        return {}


def extract_genre_hints(tags):
    """
    Extract potential genre hints from tags using numpy for efficient processing
    """
    try:
        tags_lower = tags.lower()

        # Define genre patterns
        genre_patterns = {
            'action': ['action', 'fight', 'battle', 'adventure', 'thriller'],
            'comedy': ['comedy', 'funny', 'humor', 'laugh'],
            'drama': ['drama', 'emotional', 'relationship'],
            'romance': ['romance', 'love', 'relationship'],
            'sci_fi': ['sci.fi', 'future', 'space', 'alien'],
            'fantasy': ['fantasy', 'magic', 'mythical'],
            'horror': ['horror', 'scary', 'terror']
        }

        # Use numpy for efficient counting
        genre_counts = {}
        for genre, patterns in genre_patterns.items():
            # Convert patterns to numpy array for vectorized operations
            patterns_array = np.array(patterns)
            # Use numpy to count matches
            matches = np.array([1 if pattern in tags_lower else 0 for pattern in patterns_array])
            count = np.sum(matches)
            if count > 0:
                genre_counts[genre] = int(count)  # Convert numpy int to Python int

        return genre_counts

    except (AttributeError, TypeError) as e:
        print(f"Genre extraction error: {e}")
        return {}


def get_movie_statistics(movies_df):
    """
    Get comprehensive statistics about the movies dataset using pandas
    """
    try:
        if 'tags' not in movies_df.columns:
            return {}

        # Use pandas for comprehensive analysis
        tags_series = movies_df['tags'].astype(str)

        stats = {
            'total_movies': len(movies_df),
            'tags_statistics': {
                'average_length': tags_series.str.len().mean(),
                'max_length': tags_series.str.len().max(),
                'min_length': tags_series.str.len().min(),
                'average_word_count': tags_series.str.split().str.len().mean(),
                'unique_words_total': len(set(' '.join(tags_series).split()))
            },
            'title_statistics': {
                'average_title_length': movies_df['title'].astype(str).str.len().mean(),
                'longest_title': movies_df['title'].astype(str).str.len().max(),
                'shortest_title': movies_df['title'].astype(str).str.len().min()
            } if 'title' in movies_df.columns else {}
        }

        return stats

    except (KeyError, AttributeError) as e:
        print(f"Movie statistics error: {e}")
        return {}