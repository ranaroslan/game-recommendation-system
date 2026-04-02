import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder

# Load data
df = pd.read_csv("games.csv")

# Encode genre
encoder = OneHotEncoder()
genre_encoded = encoder.fit_transform(df[['genre']]).toarray()

# Compute similarity
similarity = cosine_similarity(genre_encoded)

# Recommend function
def recommend(game_name):
    idx = df[df['game'] == game_name].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:4]

    print("Recommended games:")
    for i in scores:
        print(df.iloc[i[0]]['game'])

# Test
game = input("Enter a game: ")
recommend(game)
