import pickle
import numpy as np
import cv2
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing import image

from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.applications import EfficientNetB3

from sklearn.metrics.pairwise import cosine_similarity

from collections import Counter


# ==========================================
# LOAD MODEL
# ==========================================

model = EfficientNetB3(
    weights='imagenet',
    include_top=False,
    pooling='avg'
)


# ==========================================
# LOAD PICKLE FILES
# ==========================================

features_list = pickle.load(
    open("models/features.pkl", "rb")
)

image_paths = pickle.load(
    open("models/paths.pkl", "rb")
)

styles = pickle.load(
    open("models/styles.pkl", "rb")
)


# ==========================================
# RECOMMEND FUNCTION
# ==========================================

def recommend(img_path, style=None):

    # load query image
    img = image.load_img(
        img_path,
        target_size=(380, 380)
    )

    # convert to array
    img_data = image.img_to_array(img)

    # add batch dimension
    img_data = np.expand_dims(
        img_data,
        axis=0
    )

    # preprocess
    img_data = preprocess_input(img_data)

    # feature extraction
    query_features = model.predict(
        img_data,
        verbose=0
    ).flatten()

    # lowercase style
    if style:
        style = style.lower().strip()

    filtered_features = []
    filtered_paths = []
    filtered_styles = []

    # style filtering
    for feat, path, s in zip(
        features_list,
        image_paths,
        styles
    ):

        if (style is None) or (s == style):

            filtered_features.append(feat)

            filtered_paths.append(path)

            filtered_styles.append(s)

    print("Filtered results:", len(filtered_features))

    # fallback
    if len(filtered_features) == 0:

        filtered_features = features_list

        filtered_paths = image_paths

        filtered_styles = styles

    # cosine similarity
    similarity = cosine_similarity(
        [query_features],
        filtered_features
    )[0]

    # top 5
    indices = similarity.argsort()[-5:][::-1]

    results = [filtered_paths[i] for i in indices]

    result_styles = [filtered_styles[i] for i in indices]

    scores = [similarity[i] for i in indices]

    predicted_style = Counter(
        result_styles
    ).most_common(1)[0][0]

    return results, predicted_style, scores


# ==========================================
# USER STYLE INPUT
# ==========================================

user_style = input(

    "Enter style or press Enter to skip: "

).lower()


if user_style == "":

    user_style = None


# ==========================================
# INPUT IMAGE
# ==========================================

input_image = "My bathroom.jpg"


# ==========================================
# GET RECOMMENDATIONS
# ==========================================

results, predicted_style, scores = recommend(

    input_image,

    style=user_style
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

plt.figure(figsize=(18,5))


# input image
img = cv2.imread(input_image)

img = cv2.cvtColor(
    img,
    cv2.COLOR_BGR2RGB
)

plt.subplot(1, 6, 1)

plt.imshow(img)

plt.title(
    f"Input\nPred: {predicted_style}"
)

plt.axis('off')


# recommendations
for i, (img_path, score) in enumerate(
    zip(results, scores)
):

    img = cv2.imread(img_path)

    img = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    plt.subplot(1, 6, i+2)

    plt.imshow(img)

    plt.title(f"{score:.2f}")

    plt.axis('off')


plt.show()