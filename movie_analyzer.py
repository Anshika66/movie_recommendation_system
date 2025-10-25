import pandas as pd
import numpy as np
from collections import Counter
import re


def analyze_movies(movies_df):
    """
    Comprehensive movie dataset analysis that works with current data structure
    """
    analysis = {}

    try:
        # Basic stats
        analysis['total_movies'] = len(movies_df)
        analysis['available_columns'] = list(movies_df.columns)

        # Extract genres from tags since we don't have a dedicated genres column
        genre_analysis = extract_genres_from_tags(movies_df)
        analysis.update(genre_analysis)

        # Title analysis
        if 'title' in movies_df.columns:
            analysis['title_analysis'] = analyze_titles(movies_df)

        # Tags analysis
        if 'tags' in movies_df.columns:
            analysis['tags_analysis'] = analyze_tags_content(movies_df)

        return analysis

    except Exception as e:
        print(f"Movie analysis error: {e}")
        return {'total_movies': len(movies_df), 'error': str(e)}


def get_genre_analysis(movies_df):
    """
    Extract genre information from tags column
    """
    try:
        genre_counts = {}

        # Common genres to look for in tags
        common_genres = [
            'action', 'adventure', 'comedy', 'drama', 'horror', 'romance',
            'thriller', 'sci-fi', 'fantasy', 'mystery', 'crime', 'animation',
            'documentary', 'family', 'western', 'music', 'history', 'war'
        ]

        for tags in movies_df['tags'].dropna():
            tags_lower = str(tags).lower()
            for genre in common_genres:
                if genre in tags_lower:
                    genre_counts[genre] = genre_counts.get(genre, 0) + 1

        return dict(sorted(genre_counts.items(), key=lambda x: x[1], reverse=True))

    except Exception as e:
        print(f"Genre analysis error: {e}")
        return {}


def extract_genres_from_tags(movies_df):
    """
    Extract and analyze genres from tags column
    """
    analysis = {}

    try:
        if 'tags' not in movies_df.columns:
            return analysis

        genre_counts = get_genre_analysis(movies_df)

        analysis['total_genres_found'] = len(genre_counts)
        analysis['most_common_genres'] = list(genre_counts.items())[:10]
        analysis['top_genre'] = list(genre_counts.items())[0] if genre_counts else ('None', 0)

        return analysis

    except Exception as e:
        print(f"Genre extraction error: {e}")
        return analysis


def analyze_titles(movies_df):
    """
    Analyze movie titles
    """
    analysis = {}

    try:
        titles = movies_df['title'].dropna()

        # Title length analysis
        title_lengths = titles.astype(str).str.len()
        analysis['average_title_length'] = round(title_lengths.mean(), 1)
        analysis['longest_title'] = int(title_lengths.max())
        analysis['shortest_title'] = int(title_lengths.min())

        # Common words in titles
        all_titles = ' '.join(titles.astype(str).str.lower())
        title_words = re.findall(r'\b\w+\b', all_titles)

        # Remove common words
        stop_words = {'the', 'and', 'of', 'in', 'a', 'to', 'for', 'on', 'with', 'at', 'from', 'by'}
        meaningful_words = [word for word in title_words if word not in stop_words and len(word) > 2]

        title_word_freq = Counter(meaningful_words)
        analysis['common_title_words'] = dict(title_word_freq.most_common(8))

        # Unique title analysis
        analysis['unique_titles'] = len(titles.unique())
        analysis['duplicate_titles'] = len(titles) - len(titles.unique())

        return analysis

    except Exception as e:
        print(f"Title analysis error: {e}")
        return {}


def analyze_tags_content(movies_df):
    """
    Analyze content of tags column
    """
    analysis = {}

    try:
        tags_series = movies_df['tags'].dropna().astype(str)

        # Basic stats
        analysis['average_tag_length'] = round(tags_series.str.len().mean(), 1)
        analysis['max_tag_length'] = int(tags_series.str.len().max())
        analysis['min_tag_length'] = int(tags_series.str.len().min())

        # Word analysis
        all_tags = ' '.join(tags_series)
        words = re.findall(r'\b\w+\b', all_tags.lower())

        # Remove stop words
        stop_words = {
            'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of',
            'with', 'by', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been'
        }
        meaningful_words = [word for word in words if word not in stop_words and len(word) > 2]

        word_freq = Counter(meaningful_words)
        analysis['total_unique_words'] = len(set(meaningful_words))
        analysis['most_common_words'] = dict(word_freq.most_common(15))
        analysis['total_words_analyzed'] = len(meaningful_words)

        # Content type analysis
        content_categories = {
            'action_content': len([tags for tags in tags_series if
                                   any(word in tags.lower() for word in ['action', 'fight', 'battle', 'adventure'])]),
            'comedy_content': len([tags for tags in tags_series if
                                   any(word in tags.lower() for word in ['comedy', 'funny', 'humor', 'laugh'])]),
            'drama_content': len([tags for tags in tags_series if
                                  any(word in tags.lower() for word in ['drama', 'emotional', 'relationship'])]),
            'romance_content': len([tags for tags in tags_series if
                                    any(word in tags.lower() for word in ['romance', 'love', 'relationship'])]),
        }
        analysis['content_categories'] = content_categories

        return analysis

    except Exception as e:
        print(f"Tags analysis error: {e}")
        return {}


def get_movie_statistics(movies_df):
    """
    Get comprehensive statistics about the movies dataset
    """
    stats = {}

    try:
        stats['total_movies'] = len(movies_df)
        stats['columns_available'] = list(movies_df.columns)

        if 'title' in movies_df.columns:
            stats['unique_titles'] = len(movies_df['title'].unique())
            stats['title_completeness'] = f"{round((1 - movies_df['title'].isna().mean()) * 100, 1)}%"

        if 'tags' in movies_df.columns:
            tags_stats = analyze_tags_content(movies_df)
            stats.update(tags_stats)

        # Data quality metrics
        stats['data_quality'] = {
            'total_rows': len(movies_df),
            'complete_rows': len(movies_df.dropna()),
            'completeness_percentage': f"{round((len(movies_df.dropna()) / len(movies_df)) * 100, 1)}%"
        }

        return stats

    except Exception as e:
        print(f"Statistics error: {e}")
        return {'total_movies': len(movies_df)}


def get_content_analysis(movies_df):
    """
    Analyze content patterns across movies
    """
    content_analysis = {}

    try:
        if 'tags' not in movies_df.columns:
            return content_analysis

        tags_series = movies_df['tags'].dropna().astype(str)

        # Content type analysis using numpy for efficiency
        content_keywords = {
            'action_movies': ['action', 'fight', 'battle', 'war', 'adventure', 'thriller'],
            'comedy_movies': ['comedy', 'funny', 'humor', 'laugh', 'joke'],
            'drama_movies': ['drama', 'emotional', 'relationship', 'family', 'life'],
            'romance_movies': ['romance', 'love', 'relationship', 'couple'],
            'sci_fi_movies': ['sci-fi', 'future', 'space', 'alien', 'technology'],
            'fantasy_movies': ['fantasy', 'magic', 'mythical', 'supernatural']
        }

        for content_type, keywords in content_keywords.items():
            # Use numpy for efficient counting
            keyword_array = np.array(keywords)
            count = 0

            for tags in tags_series:
                tags_lower = tags.lower()
                # Vectorized check for any keyword presence
                if np.any([keyword in tags_lower for keyword in keyword_array]):
                    count += 1

            content_analysis[content_type] = count

        # Calculate percentages
        total_movies = len(tags_series)
        if total_movies > 0:
            for content_type in content_analysis:
                content_analysis[
                    f'{content_type}_percentage'] = f"{(content_analysis[content_type] / total_movies) * 100:.1f}%"

        return content_analysis

    except Exception as e:
        print(f"Content analysis error: {e}")
        return {}