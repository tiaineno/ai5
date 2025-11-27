import numpy as np

from perceptron import get_images, get_chars

def knn_predict(train_data, sample, k=3):
    distances = []
    for x, y in train_data:
        distance = np.linalg.norm(np.array(sample) - np.array(x))
        distances.append((distance, y))

    distances.sort(key=lambda x: x[0])
    distances = distances[:k]
    class_labels = [label for _, label in distances]
    most_common_label = max(set(class_labels), key=class_labels.count)

    return most_common_label

def knn_test(train_data, test_data, k=3):
    correct_predictions = 0
    for x, y in test_data:
        predicted_class = knn_predict(train_data, x, k)
        if predicted_class == y:
            correct_predictions += 1

    accuracy = correct_predictions / len(test_data)
    return accuracy

IMGS_FILE = 'mnist-x.data'
CHARS_FILE = 'mnist-y.data'
idata = get_images(IMGS_FILE)
cdata = get_chars(CHARS_FILE)

train_data = [(v, c) for (v, c) in zip(idata[:5000], cdata[:5000])]
test_data = [(v, c) for (v, c) in zip(idata[5000:], cdata[5000:])]

print(f"Testing KNN with k=3...")
accuracy = knn_test(train_data, test_data, k=3)
print(f"Accuracy: {accuracy:.4f}")
