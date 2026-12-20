
import numpy as np
from PIL import Image
from pathlib import Path

# Загрузка TensorFlow Lite
try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter


MODEL_PATH = "models/MobileNetV2.tflite"
LABELS_PATH = "models/labels.txt"


def load_labels():
    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        return [line.strip() for line in file]


def classify_image(image_path):
    # Проверка файлов
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(
            "Модель не найдена. Сначала запустите download_model.py"
        )

    if not Path(image_path).exists():
        raise FileNotFoundError(
            f"Изображение не найдено: {image_path}"
        )

    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    height = input_details[0]["shape"][1]
    width = input_details[0]["shape"][2]

    image = Image.open(image_path).convert("RGB")
    image = image.resize((width, height), Image.Resampling.BILINEAR)

    image_array = np.asarray(image, dtype=np.float32)

    image_array = (image_array - 127.5) / 127.5

    input_data = np.expand_dims(image_array, axis=0)


    interpreter.set_tensor(
        input_details[0]["index"],
        input_data
    )

    interpreter.invoke()

    predictions = interpreter.get_tensor(
        output_details[0]["index"]
    )[0]

    labels = load_labels()


    top_indices = np.argsort(predictions)[-5:][::-1]

    print("\nРезультаты классификации:")
    print("-------------------------")

    for index in top_indices:
        label = labels[index] if index < len(labels) else str(index)
        confidence = predictions[index] * 100

        print(f"{label}: {confidence:.2f}%")


if __name__ == "__main__":
    image_path = "images/test.jpg"
    classify_image(image_path)
