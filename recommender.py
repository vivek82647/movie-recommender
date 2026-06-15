import pandas as pd
movies = pd.read_csv(r"C:\Users\VIVEK SHARMA\Desktop\movie_recommender\ml-latest-small\movies.csv")
ratings = pd.read_csv(r"C:\Users\VIVEK SHARMA\Desktop\movie_recommender\ml-latest-small\ratings.csv")

print(movies.head())
print(ratings.head())
