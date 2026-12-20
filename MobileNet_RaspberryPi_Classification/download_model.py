
import urllib.request
import tarfile
import io
from pathlib import Path


MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


MODEL_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/"
    "models/tflite_11_05_08/mobilenet_v2_1.0_224.tgz"
)

LABELS_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/"
    "data/ImageNetLabels.txt"
)

MODEL_PATH = MODELS_DIR / "MobileNetV2.tflite"
LABELS_PATH = MODELS_DIR / "labels.txt"


def download_model():
    print("Скачивание MobileNetV2...")

    with urllib.request.urlopen(MODEL_URL) as response:
        archive_data = response.read()

    print("Распаковка модели...")

    with tarfile.open(fileobj=io.BytesIO(archive_data),
                      mode="r:gz") as archive:

        model_files = [
            member for member in archive.getmembers()
            if member.isfile() and member.name.endswith(".tflite")
        ]

        if not model_files:
            raise RuntimeError("В архиве не найден файл .tflite")

        model_file = archive.extractfile(model_files[0])

        if model_file is None:
            raise RuntimeError("Не удалось прочитать модель")

        MODEL_PATH.write_bytes(model_file.read())

    print("Скачивание меток ImageNet...")

    urllib.request.urlretrieve(LABELS_URL, LABELS_PATH)

    print("Загрузка завершена!")
    print("Модель:", MODEL_PATH)
    print("Метки:", LABELS_PATH)


if __name__ == "__main__":
    download_model()
