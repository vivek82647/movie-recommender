from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

movies = pd.read_csv(r"C:\Users\VIVEK SHARMA\Desktop\movie_recommender\ml-latest-small\movies.csv")
ratings = pd.read_csv(r"C:\Users\VIVEK SHARMA\Desktop\movie_recommender\ml-latest-small\ratings.csv")

movie_ratings = ratings.merge(movies, on="movieId")
user_movie_matrix = movie_ratings.pivot_table(index="userId", columns="title", values="rating").fillna(0)
user_similarity = cosine_similarity(user_movie_matrix)

def recommend_movies(user_id, num=5):
    user_index = user_id - 1
    similar_users = sorted(list(enumerate(user_similarity[user_index])), key=lambda x: x[1], reverse=True)[1:6]
    recommended = []
    for similar_user, score in similar_users:
        movies_watched = user_movie_matrix.iloc[similar_user]
        top_movies = movies_watched[movies_watched > 0].sort_values(ascending=False).head(3)
        recommended.extend(top_movies.index.tolist())
    return list(set(recommended))[:num]

def recommend_by_movie(movie_name, num=5):
    if movie_name not in user_movie_matrix.columns:
        return []
    movie_vector = user_movie_matrix[movie_name].values.reshape(1, -1)
    movie_similarity = cosine_similarity(movie_vector, user_movie_matrix.T)[0]
    similar_indices = movie_similarity.argsort()[::-1][1:num+1]
    return [user_movie_matrix.columns[i] for i in similar_indices]

@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = []
    user_id = None
    if request.method == "POST":
        user_id = int(request.form["user_id"])
        recommendations = recommend_movies(user_id)
    return render_template("index.html", recommendations=recommendations, user_id=user_id)

@app.route("/movie", methods=["GET", "POST"])
def movie_search():
    recommendations = []
    movie_name = None
    error = None
    if request.method == "POST":
        movie_name = request.form["movie_name"]
        recommendations = recommend_by_movie(movie_name)
        if not recommendations:
            error = "Movie not found! Check spelling."
    return render_template("movie.html", recommendations=recommendations, movie_name=movie_name, error=error)

if __name__ == "__main__":
    app.run(debug=True)