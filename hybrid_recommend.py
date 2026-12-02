import pickle
import numpy as np
import cv2

from tensorflow.keras.preprocessing import image

from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.applications import EfficientNetB3

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans

from collections import Counter



model = EfficientNetB3(
    weights='imagenet',
    include_top=False,
    pooling='avg'
)



features_list = pickle.load(
    open("modezls/features.pkl", "rb")
)

image_paths = pickle.load(
    open("models/paths.pkl", "rb")
)

styles = pickle.load(
    open("models/styles.pkl", "rb")
)



def extract_color(img_path):

    img = cv2.imread(img_path)

    img = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    img = cv2.resize(
        img,
        (100, 100)
    )

    pixels = img.reshape(-1, 3)

    kmeans = KMeans(
        n_clusters=1,
        random_state=42
    )

    kmeans.fit(pixels)

    dominant_color = kmeans.cluster_centers_[0]

    return dominant_color




def color_similarity(color1, color2):

    distance = np.linalg.norm(
        color1 - color2
    )

    similarity = 1 / (1 + distance)

    return similarity




def recommend(img_path, style=None):



    img = image.load_img(
        img_path,
        target_size=(380, 380)
    )

    img_data = image.img_to_array(img)

    img_data = np.expand_dims(
        img_data,
        axis=0
    )

    img_data = preprocess_input(img_data)

    query_features = model.predict(
        img_data,
        verbose=0
    ).flatten()




    query_color = extract_color(img_path)


    if style:
        style = style.lower().strip()

    filtered_features = []
    filtered_paths = []
    filtered_styles = []

    for feat, path, s in zip(
        features_list,
        image_paths,
        styles
    ):

        if (style is None) or (s == style):

            filtered_features.append(feat)

            filtered_paths.append(path)

            filtered_styles.append(s)


    # fallback
    if len(filtered_features) == 0:

        filtered_features = features_list

        filtered_paths = image_paths

        filtered_styles = styles




    visual_similarity = cosine_similarity(
        [query_features],
        filtered_features
    )[0]



    final_scores = []

    for i, path in enumerate(filtered_paths):

        # --------------------------------------
        # COLOR SIMILARITY
        # --------------------------------------

        dataset_color = extract_color(path)

        color_score = color_similarity(
            query_color,
            dataset_color
        )


     

        style_bonus = 0

        if style is not None:

            if filtered_styles[i] == style:
                style_bonus = 0.1


  

        final_score = (

            0.6 * visual_similarity[i]

            +

            0.3 * color_score

            +

            style_bonus
        )

        final_scores.append(final_score)


  

    indices = np.argsort(final_scores)[-5:][::-1]

    results = [filtered_paths[i] for i in indices]

    result_styles = [filtered_styles[i] for i in indices]

    scores = [
        round(final_scores[i] * 100, 2)
        for i in indices
    ]



    predicted_style = Counter(
        result_styles
    ).most_common(1)[0][0]


    return results, predicted_style, scores