"""
Neural Style Transfer Engine
Combines the content of one image with the artistic style of another
using a pre-trained VGG19 convolutional neural network (TensorFlow/Keras).

Usage:
    python neural_style_transfer.py content.jpg style.jpg output.jpg
"""
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import vgg19
from tensorflow.keras.preprocessing.image import load_img, img_to_array

CONTENT_LAYERS = ["block5_conv2"]
STYLE_LAYERS = ["block1_conv1", "block2_conv1", "block3_conv1",
                "block4_conv1", "block5_conv1"]
CONTENT_WEIGHT = 1e4
STYLE_WEIGHT = 1e-2


def load_and_process_image(path, size=512):
    img = load_img(path, target_size=(size, size))
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    return vgg19.preprocess_input(img)


def deprocess_image(img):
    img = img.reshape((img.shape[1], img.shape[2], 3))
    img[:, :, 0] += 103.939
    img[:, :, 1] += 116.779
    img[:, :, 2] += 123.68
    img = img[:, :, ::-1]  # BGR -> RGB
    return np.clip(img, 0, 255).astype("uint8")


def gram_matrix(tensor):
    channels = int(tensor.shape[-1])
    a = tf.reshape(tensor, (-1, channels))
    n = tf.shape(a)[0]
    return tf.matmul(a, a, transpose_a=True) / tf.cast(n, tf.float32)


def get_feature_representations(model, content_path, style_path):
    content_image = load_and_process_image(content_path)
    style_image = load_and_process_image(style_path)
    style_outputs = model(style_image)
    content_outputs = model(content_image)
    style_features = [gram_matrix(f) for f in style_outputs[:len(STYLE_LAYERS)]]
    content_features = content_outputs[len(STYLE_LAYERS):]
    return style_features, content_features


def compute_loss(model, loss_weights, init_image, style_features, content_features):
    style_weight, content_weight = loss_weights
    outputs = model(init_image)
    style_outputs = outputs[:len(STYLE_LAYERS)]
    content_outputs = outputs[len(STYLE_LAYERS):]
    style_score = tf.add_n([
        tf.reduce_mean((gram_matrix(style_outputs[i]) - style_features[i]) ** 2)
        for i in range(len(STYLE_LAYERS))])
    content_score = tf.add_n([
        tf.reduce_mean((content_outputs[i] - content_features[i]) ** 2)
        for i in range(len(CONTENT_LAYERS))])
    style_score *= style_weight / len(STYLE_LAYERS)
    content_score *= content_weight / len(CONTENT_LAYERS)
    return style_score + content_score


def run_style_transfer(content_path, style_path, output_path, iterations=200):
    vgg = vgg19.VGG19(include_top=False, weights="imagenet")
    vgg.trainable = False
    outputs = [vgg.get_layer(name).output for name in STYLE_LAYERS + CONTENT_LAYERS]
    model = tf.keras.Model([vgg.input], outputs)

    style_features, content_features = get_feature_representations(
        model, content_path, style_path)
    init_image = load_and_process_image(content_path)
    init_image = tf.Variable(init_image, dtype=tf.float32)
    optimizer = tf.optimizers.Adam(learning_rate=5.0, beta_1=0.99, epsilon=1e-1)

    for i in range(iterations):
        with tf.GradientTape() as tape:
            loss = compute_loss(model, (STYLE_WEIGHT, CONTENT_WEIGHT),
                                init_image, style_features, content_features)
        grad = tape.gradient(loss, init_image)
        optimizer.apply_gradients([(grad, init_image)])
        init_image.assign(tf.clip_by_value(init_image, -103.939, 255 - 103.939))
        if i % 20 == 0:
            print(f"Iteration {i}: loss = {loss.numpy():.4e}")

    result = deprocess_image(init_image.numpy())
    tf.keras.preprocessing.image.save_img(output_path, result)
    print(f"Saved stylized image to {output_path}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python neural_style_transfer.py content.jpg style.jpg output.jpg")
        sys.exit(1)
    run_style_transfer(sys.argv[1], sys.argv[2], sys.argv[3])
