from ultralytics import YOLO

def train_yolo():
    # Carga el modelo existente para fine-tuning
    model = YOLO('app1/best.pt')
    
    # Entrena usando la configuración de dataset
    model.train(data='train_dataset.yaml', epochs=50, imgsz=640, batch=16, patience=10)
    
    # Guarda el mejor modelo entrenado
    model.save('app1/best_new.pt')

if __name__ == '__main__':
    train_yolo()
