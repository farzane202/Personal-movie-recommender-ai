
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Sample movie database

movies = pd.DataFrame([
    {"title": "Inception", "genre": "Action,Sci-Fi", "director": "Christopher Nolan", "rating": 8.8},
    {"title": "The Dark Knight", "genre": "Action,Drama", "director": "Christopher Nolan", "rating": 9.0},
    {"title": "La La Land", "genre": "Romance,Musical", "director": "Damien Chazelle", "rating": 8.0},
    {"title": "Parasite", "genre": "Thriller,Drama", "director": "Bong Joon-ho", "rating": 8.6},
    {"title": "Interstellar", "genre": "Sci-Fi,Adventure", "director": "Christopher Nolan", "rating": 8.6},
    {"title": "The Matrix", "genre": "Action,Sci-Fi", "director": "Lana Wachowski", "rating": 8.7},
])


movies["features"] = movies["genre"] + "," + movies["director"]


vectorizer = CountVectorizer()
feature_vectors = vectorizer.fit_transform(movies["features"])


similarity_matrix = cosine_similarity(feature_vectors)



def recommend_movie(movie_title, movies=movies, similarity_matrix=similarity_matrix):
    """
    Recommend 3 movies similar to the input movie based on features.
    """
    if movie_title not in movies["title"].values:
        print(" Movie not found in the database.")
        return []

    idx = movies[movies["title"] == movie_title].index[0]
    similarity_scores = list(enumerate(similarity_matrix[idx]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
    
    # Recommend top 3 similar movies excluding the input movie itself
    recommended_idx = [i[0] for i in similarity_scores[1:4]]
    recommendations = movies.iloc[recommended_idx]["title"].tolist()
    return recommendations



print(" Welcome to My Personal Movie Recommender!")

while True:
    movie_input = input("\nEnter a movie you like (or 'exit' to quit): ")
    if movie_input.lower() == "exit":
        print("Goodbye! Enjoy your movies! ")
        break
    recommended = recommend_movie(movie_input)
    if recommended:
        print("You might also like these movies:")
        for r in recommended:
            print(f"- {r}")