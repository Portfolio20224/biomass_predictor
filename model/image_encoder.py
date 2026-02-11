import tensorflow as tf

def load_image_encoder(model_path):
    full = tf.keras.models.load_model(model_path)
    encoder = tf.keras.Model(
        inputs=full.input,
        outputs=full.layers[-2].output,
    )
    encoder.trainable = False
    return encoder