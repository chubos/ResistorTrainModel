import os
import yaml
import zipfile
from ultralytics import YOLO


def train_model():
    zip_path = 'database.zip'
    dataset_dir = 'dataset_extracted'
    model_name = 'yolov8n.pt'  # Model Nano - najlepszy pod telefony

    # Rozpakowanie danych
    if not os.path.exists(dataset_dir):
        print(f"Rozpakowywanie {zip_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(dataset_dir)

    yaml_path = os.path.join(dataset_dir, 'data.yaml')
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)

    # Ścieżki
    abs_dataset_path = os.path.abspath(dataset_dir)
    config['path'] = abs_dataset_path
    config['train'] = 'train/images'
    config['val'] = 'valid/images'

    with open(yaml_path, 'w') as f:
        yaml.dump(config, f)

    print(f"Dataset gotowy w: {abs_dataset_path}")

    # Ładowanie modelu i trening
    model = YOLO(model_name)

    # Dopasowane parametry (małe rezystory + kolory)
    model.train(
        data=yaml_path,
        epochs=100,
        imgsz=640,
        batch=16,
        scale=0.1,  # Skala 0.1 dla małych obiektów
        mosaic=1.0,  # Łączenie zdjęć dla lepszej detekcji
        hsv_h=0.015,  # Stabilność kolorów
        hsv_s=0.7,  # Odporność na oświetlenie
        hsv_v=0.4,  # Odporność na cienie
        device='cpu',  # 0 = GPU NVIDIA, 'cpu' = procesor
        project='resistor_project',
        name='v1_detector'
    )

    # Eksport do TFLite
    print("Trening zakończony. Eksportuję do TFLite...")
    best_model_path = os.path.join('resistor_project', 'v1_detector', 'weights', 'best.pt')
    if os.path.exists(best_model_path):
        m = YOLO(best_model_path)
        m.export(format='tflite')


if __name__ == '__main__':
    train_model()