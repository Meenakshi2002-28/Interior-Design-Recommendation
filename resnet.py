import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing import image

from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.applications import ResNet50

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# DATASET PATH
# ==========================================

base_path = "dataset"


# ==========================================
# LOAD RESNET50
# ==========================================

model = ResNet50(

    weights='imagenet',

    include_top=False,

    pooling='avg'
)


# ==========================================
# STORAGE LISTS
# ==========================================

features_list = []

image_paths = []

styles = []


print("\nExtracting features using ResNet50...\n")


# ==========================================
# FEATURE EXTRACTION
# ==========================================

for root, dirs, files in os.walk(base_path):

    # skip hidden folders
    dirs[:] = [d for d in dirs if not d.startswith('.')]

    for file in files:

        if file.endswith((".jpg", ".png", ".jpeg")):

            img_path = os.path.join(root, file)

            try:

                # --------------------------------------
                # LOAD IMAGE
                # --------------------------------------

                img = image.load_img(

                    img_path,

                    target_size=(224, 224)
                )


                # --------------------------------------
                # IMAGE TO ARRAY
                # --------------------------------------

                img_data = image.img_to_array(img)


                # --------------------------------------
                # ADD BATCH DIMENSION
                # --------------------------------------

                img_data = np.expand_dims(

                    img_data,

                    axis=0
                )


                # --------------------------------------
                # PREPROCESS
                # --------------------------------------

                img_data = preprocess_input(img_data)


                # --------------------------------------
                # FEATURE EXTRACTION
                # --------------------------------------

                features = model.predict(

                    img_data,

                    verbose=0
                )


                # --------------------------------------
                # FLATTEN FEATURES
                # --------------------------------------

                features = features.flatten()


                # --------------------------------------
                # STORE FEATURES
                # --------------------------------------

                features_list.append(features)

                image_paths.append(img_path)


                # --------------------------------------
                # GET STYLE LABEL
                # --------------------------------------

                style = os.path.basename(

                    os.path.dirname(img_path)
                )

                styles.append(style.lower())

                print("Done:", img_path)


            except Exception as e:

                print("Skipped:", img_path)

                print(e)


print("\nFeature extraction completed!")


# ==========================================
# CREATE MODELS FOLDER
# ==========================================

os.makedirs("models", exist_ok=True)


# ==========================================
# SAVE PICKLE FILES
# ==========================================

pickle.dump(

    features_list,

    open("models/resnet_features.pkl", "wb")
)

pickle.dump(

    image_paths,

    open("models/resnet_paths.pkl", "wb")
)

pickle.dump(

    styles,

    open("models/resnet_styles.pkl", "wb")
)

print("\nPickle files saved!")


# ==========================================
# PREPARE DATA
# ==========================================

X = np.array(features_list)

y = np.array(styles)


# ==========================================
# NORMALIZATION
# ==========================================

print("\nNormalizing features...\n")

scaler = StandardScaler()

X = scaler.fit_transform(X)


# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42,

    stratify=y
)


# ==========================================
# BASELINE SVM
# ==========================================

print("\nTraining baseline SVM...\n")

baseline_model = SVC(

    kernel='rbf',

    class_weight='balanced'
)

baseline_model.fit(

    X_train,

    y_train
)


# ==========================================
# BASELINE PREDICTION
# ==========================================

y_pred_baseline = baseline_model.predict(

    X_test
)


# ==========================================
# BASELINE ACCURACY
# ==========================================

baseline_accuracy = accuracy_score(

    y_test,

    y_pred_baseline
)

print(

    "\nBaseline Accuracy: {:.2f}%".format(

        baseline_accuracy * 100
    )
)


# ==========================================
# HYPERPARAMETER TUNING
# ==========================================

print("\nRunning Hyperparameter Tuning...\n")


param_grid = {

    'C': [0.1, 1, 10, 50],

    'gamma': ['scale', 0.01, 0.001],

    'kernel': ['rbf'],

    'class_weight': ['balanced']
}


grid_search = GridSearchCV(

    estimator=SVC(),

    param_grid=param_grid,

    cv=3,

    scoring='accuracy',

    n_jobs=-1,

    verbose=2
)


# ==========================================
# TRAIN TUNED MODEL
# ==========================================

grid_search.fit(

    X_train,

    y_train
)


# ==========================================
# BEST MODEL
# ==========================================

tuned_model = grid_search.best_estimator_


# ==========================================
# PREDICTIONS
# ==========================================

y_pred_tuned = tuned_model.predict(

    X_test
)


# ==========================================
# ACCURACY
# ==========================================

tuned_accuracy = accuracy_score(

    y_test,

    y_pred_tuned
)


# ==========================================
# RESULTS
# ==========================================

print("\n========== RESULTS ==========\n")

print("Best Parameters:")

print(grid_search.best_params_)

print(

    "\nBaseline Accuracy: {:.2f}%".format(

        baseline_accuracy * 100
    )
)

print(

    "Tuned Accuracy: {:.2f}%".format(

        tuned_accuracy * 100
    )
)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\nClassification Report:\n")

print(

    classification_report(

        y_test,

        y_pred_tuned
    )
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(

    y_test,

    y_pred_tuned
)

print("\nConfusion Matrix:\n")

print(cm)


# ==========================================
# SAVE MODEL
# ==========================================

pickle.dump(

    tuned_model,

    open("models/resnet_svm_model.pkl", "wb")
)

pickle.dump(

    scaler,

    open("models/resnet_scaler.pkl", "wb")
)

print("\nModel and scaler saved!")