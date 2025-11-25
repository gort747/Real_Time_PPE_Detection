from ultralytics import YOLO

# Carga tu modelo
model = YOLO("best.pt")

# Imprimir clases
print("\nCLASES DEL MODELO:")
print(model.names)
