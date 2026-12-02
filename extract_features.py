import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing import image

from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.applications import EfficientNetB3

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



base_path = "dataset"




model = EfficientNetB3(
    weights='imagenet',
    include_top=False,
    pooling='avg'
)


features_list = []
image_paths = []
styles = []


print("\nExtracting features...\n")



for root, dirs, files in os.walk(base_path):

    dirs[:] = [d for d in dirs if not d.startswith('.')]

    for file in files:

        if file.endswith((".jpg", ".png", ".jpeg")):

            img_path = os.path.join(root, file)

            try:

    
                img = image.load_img(
                    img_path,
                    target_size=(380, 380)
                )

                img_data = image.img_to_array(img)

                # add batch dimension
                img_data = np.expand_dims(
                    img_data,
                    axis=0
                )

                img_data = preprocess_input(img_data)

                features = model.predict(
                    img_data,
                    verbose=0
                )
                features = features.flatten()

                features_list.append(features)

                image_paths.append(img_path)

                style = os.path.basename(
                    os.path.dirname(img_path)
                )

                styles.append(style.lower())

                print("Done:", img_path)

            except Exception as e:

                print("Skipped:", img_path)
                print(e)


print("\nFeature extraction completed!")


 
os.makedirs("models", exist_ok=True)


pickle.dump(
    features_list,
    open("models/features.pkl", "wb")
)

pickle.dump(
    image_paths,
    open("models/paths.pkl", "wb")
)

pickle.dump(
    styles,
    open("models/styles.pkl", "wb")
)

print("\nPickle files saved!")



X = np.array(features_list)

y = np.array(styles)



print("\nNormalizing features...\n")

scaler = StandardScaler()

X = scaler.fit_transform(X)



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



print("\nTraining baseline SVM...\n")

baseline_model = SVC(
    kernel='rbf',
    class_weight='balanced'
)

baseline_model.fit(
    X_train,
    y_train
)


y_pred_baseline = baseline_model.predict(
    X_test
)


baseline_accuracy = accuracy_score(
    y_test,
    y_pred_baseline
)

print(
    "\nBaseline Accuracy: {:.2f}%".format(
        baseline_accuracy * 100
    )
)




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



grid_search.fit(
    X_train,
    y_train
)


tuned_model = grid_search.best_estimator_


y_pred_tuned = tuned_model.predict(
    X_test
)

tuned_accuracy = accuracy_score(
    y_test,
    y_pred_tuned
)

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


print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred_tuned
    )
)


cm = confusion_matrix(
    y_test,
    y_pred_tuned
)


pickle.dump(
    tuned_model,
    open("models/svm_model.pkl", "wb")
)

pickle.dump(
    scaler,
    open("models/scaler.pkl", "wb")
)

print("\nModel and scaler saved!")