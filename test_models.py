
import tensorflow as tf
import os

print("DOCUSHIELD MODEL TEST")

classifier_path = "Model/docushield_final_classifier.keras"
localizer_path = "Model/docushield_final_localization.keras"

# Load classifier
print("\nLoading classifier...")

classifier = tf.keras.models.load_model(
    classifier_path,
    compile=False
)

print("Classifier loaded!")
print("Input:", classifier.input_shape)
print("Output:", classifier.output_shape)

# Load localization model
print("\nLoading localization model...")

localizer = tf.keras.models.load_model(
    localizer_path,
    compile=False
)

print("Localization model loaded!")
print("Input:", localizer.input_shape)
print("Output:", localizer.output_shape)

print("\nBOTH MODELS LOADED SUCCESSFULLY!")
