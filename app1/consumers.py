import base64
import json
import cv2
import numpy as np
import pygame
import asyncio
import time
import traceback
import pytz
import sqlite3
from collections import deque
from channels.generic.websocket import AsyncWebsocketConsumer
from datetime import datetime

# ✅ Verificar dependencias
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
    print("✅ YOLO disponible")
except ImportError as e:
    YOLO_AVAILABLE = False
    print(f"⚠️ YOLO no disponible: {e}")

try:
    from transformers import DetrForObjectDetection, DetrImageProcessor
    import torch
    TRANSFORMERS_AVAILABLE = True
    print("✅ Transformers disponible")
except ImportError as e:
    TRANSFORMERS_AVAILABLE = False
    print(f"⚠️ Transformers no disponible: {e}")

# Configuración
CONFIDENCE_THRESHOLD = 0.3
INFERENCE_SKIP = 3
GLASSES_CHECK_EVERY = 8        # Revisar gafas cada 8 frames (más espaciado)
GLASSES_CONFIDENCE_THRESHOLD = 0.5  # Umbral para detección de gafas

# Variables globales
model = None
detr_processor = None
detr_model = None
video_capture = None
alert_sound = None
conn = None
cursor = None
resources_initialized = False
_resources_lock = asyncio.Lock()

def setup_database():
    """Configurar base de datos SQLite"""
    try:
        conn_local = sqlite3.connect('detections.db')
        cursor_local = conn_local.cursor()
        cursor_local.execute('''CREATE TABLE IF NOT EXISTS detections (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            class_id INTEGER,
                            class_name TEXT,
                            confidence REAL,
                            track_id INTEGER,
                            bbox TEXT,
                            has_glasses BOOLEAN,
                            glasses_confidence REAL,
                            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                        )''')
        conn_local.commit()
        print("✅ Base de datos configurada")
        return conn_local, cursor_local
    except Exception as e:
        print(f"❌ Error configurando base de datos: {e}")
        return None, None

def generate_test_frame(frame_id=0):
    """Generar frame de prueba cuando no hay cámara"""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, "MODO PRUEBA - Sin Camara", (50, 200), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Frame: {frame_id}", (150, 240), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # Simular detección de prueba con gafas
    cv2.rectangle(frame, (200, 150), (400, 350), (0, 255, 0), 2)
    cv2.putText(frame, "Persona (0.85)", (200, 140), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(frame, "👓 GAFAS (0.75)", (200, 370), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    return frame

def initialize_camera():
    """Inicializar cámara con múltiples intentos"""
    print("📹 Inicializando cámara...")
    
    for camera_index in range(0, 3):
        try:
            print(f"  Probando cámara índice {camera_index}...")
            cap = cv2.VideoCapture(camera_index)
            
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"✅ Cámara {camera_index} funciona - Resolución: {frame.shape}")
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    return cap
                else:
                    print(f"⚠️ Cámara {camera_index} abierta pero no lee frames")
                    cap.release()
            else:
                print(f"❌ Cámara {camera_index} no se pudo abrir")
                if cap:
                    cap.release()
                    
        except Exception as e:
            print(f"❌ Error con cámara {camera_index}: {e}")
            if 'cap' in locals():
                cap.release()
    
    print("❌ No se encontró ninguna cámara funcionando")
    return None

def blocking_init_resources():
    """Inicializar recursos pesados"""
    global model, detr_processor, detr_model, video_capture, alert_sound, conn, cursor
    global TRANSFORMERS_AVAILABLE, YOLO_AVAILABLE

    print("🔄 ========== INICIALIZANDO RECURSOS ==========")
    
    # 1. Configurar cámara
    video_capture = initialize_camera()
    
    if video_capture is None:
        print("⚠️ Usando modo sin cámara")
    
    # 2. Cargar modelos de IA
    if TRANSFORMERS_AVAILABLE:
        try:
            print("📦 Cargando modelo DETR...")
            detr_processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
            detr_model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")
            detr_model.eval()
            print("✅ DETR cargado exitosamente")
        except Exception as e:
            print(f"❌ Error cargando DETR: {e}")
            TRANSFORMERS_AVAILABLE = False

    # 3. Fallback a YOLO
    if YOLO_AVAILABLE and not TRANSFORMERS_AVAILABLE:
        try:
            print("📦 Cargando modelo YOLO...")
            model = YOLO('app1/best.pt')
            print("✅ YOLO cargado como respaldo")
        except Exception as e:
            print(f"❌ Error cargando YOLO: {e}")

    # 4. Configurar sonido
    try:
        pygame.mixer.init()
        alert_sound = pygame.mixer.Sound("app1/alert.mp3")
        print("✅ Sonido configurado")
    except Exception as e:
        print(f"⚠️ Sonido no disponible: {e}")
        alert_sound = None

    # 5. Base de datos
    conn, cursor = setup_database()

    print("🎯 ========== INICIALIZACIÓN COMPLETADA ==========")

def try_open_camera():
    """Intentar reabrir la cámara"""
    global video_capture
    print("🔄 Intentando reconectar cámara...")
    video_capture = initialize_camera()

class VideoStreamConsumer(AsyncWebsocketConsumer):
    active_connections = set()
    current_class_ids = []
    tracked_objects = {}
    object_entry_time = {}
    object_counter = 0  
    ALERT_TIME_THRESHOLD = 3
    last_glasses_check = {}  # Para controlar frecuencia de detección de gafas

    # Mapeo de clases DETR
    DETR_CLASS_MAPPING = {
        1: 0,   # persona -> casco
        63: 3,  # chaleco -> chaleco de seguridad
    }

    async def ensure_resources(self):
        """Asegurar que los recursos estén inicializados"""
        global resources_initialized
        if resources_initialized:
            return
        async with _resources_lock:
            if resources_initialized:
                return
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, blocking_init_resources)
            resources_initialized = True

    async def connect(self):
        print("🔌 ========== CONEXIÓN WEBSOCKET ESTABLECIDA ==========")
        self.active_connections.add(self)
        await self.accept()
        self.streaming = True
        self.last_detections = []
        self.frame_id = 0
        self.last_glasses_check = {}  # Inicializar tracking de gafas

        await self.ensure_resources()

        if len(self.active_connections) == 1:
            print("🎥 Iniciando streaming de video...")
            asyncio.create_task(self.stream_video())

    async def disconnect(self, close_code):
        print(f"🔌 ========== CONEXIÓN WEBSOCKET CERRADA ==========")
        self.active_connections.discard(self)
        self.streaming = False

    async def receive(self, text_data):
        """Recibir mensajes del cliente"""
        try:
            data = json.loads(text_data)
            if data.get('action') == 'set_class_ids':
                self.current_class_ids = data.get('class_ids', [])
                print(f"🎯 Clases configuradas: {self.current_class_ids}")
        except Exception as e:
            print(f"❌ Error procesando mensaje: {e}")

    def calculate_iou(self, box1, box2):
        """Calcular Intersection over Union"""
        x1, y1, x2, y2 = box1
        x1_b, y1_b, x2_b, y2_b = box2
        
        inter_x1 = max(x1, x1_b)
        inter_y1 = max(y1, y1_b)
        inter_x2 = min(x2, x2_b)
        inter_y2 = min(y2, y2_b)
        
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        area1 = (x2 - x1) * (y2 - y1)
        area2 = (x2_b - x1_b) * (y2_b - y1_b)
        
        union_area = area1 + area2 - inter_area
        return inter_area / union_area if union_area != 0 else 0

    def detect_glasses_opencv(self, frame, bbox):
        """🔥 DETECCIÓN REAL DE GAFAS usando OpenCV + Lógica visual"""
        try:
            x1, y1, x2, y2 = bbox
            h, w = frame.shape[:2]
            
            # Expandir región de interés para la cara
            face_padding = int((x2 - x1) * 0.4)
            face_x1 = max(0, x1 - face_padding)
            face_y1 = max(0, y1 - face_padding)
            face_x2 = min(w, x2 + face_padding)
            face_y2 = min(h, y2 + face_padding)
            
            # Extraer región de la cara
            face_roi = frame[face_y1:face_y2, face_x1:face_x2]
            if face_roi.size == 0:
                return None, 0.0
            
            # Convertir a escala de grises
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            
            # 1. Detectar bordes para encontrar monturas de gafas
            edges = cv2.Canny(gray, 50, 150)
            
            # 2. Buscar contornos que podrían ser monturas
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 3. Características para detectar gafas
            glasses_features = 0
            total_score = 0
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 50 or area > 3000:  # Filtrar por tamaño
                    continue
                    
                # Verificar si el contorno tiene forma rectangular (como monturas)
                perimeter = cv2.arcLength(contour, True)
                if perimeter == 0:
                    continue
                    
                # Aproximar el contorno
                approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
                
                # Las monturas suelen tener 4-8 lados
                if len(approx) >= 4 and len(approx) <= 8:
                    # Calcular relación de aspecto
                    x, y, w_cnt, h_cnt = cv2.boundingRect(approx)
                    aspect_ratio = w_cnt / h_cnt if h_cnt > 0 else 0
                    
                    # Las monturas suelen ser más anchas que altas
                    if 1.5 < aspect_ratio < 4.0:
                        glasses_features += 1
                        total_score += min(area / 1000.0, 1.0)  # Normalizar score
            
            # 4. Análisis de color/intensidad en región de ojos
            eye_region_height = int(face_roi.shape[0] * 0.4)  # Parte superior de la cara
            eye_region = gray[:eye_region_height, :]
            
            if eye_region.size > 0:
                # Las gafas suelen crear regiones más oscuras
                mean_intensity = np.mean(eye_region)
                intensity_score = max(0, (100 - mean_intensity) / 100.0)  # Más oscuro = más probable gafas
                
                # Buscar patrones de líneas horizontales (monturas)
                sobel_y = cv2.Sobel(eye_region, cv2.CV_64F, 0, 1, ksize=3)
                horizontal_lines = np.sum(np.abs(sobel_y) > 50) / eye_region.size
                
                total_score += intensity_score * 0.3
                total_score += horizontal_lines * 0.2
            
            # 5. Combinar características
            feature_score = min(glasses_features * 0.2, 0.6)  # Máximo 0.6 por características
            final_score = min(total_score + feature_score, 1.0)
            
            print(f"👓 Score gafas: {final_score:.3f} (características: {glasses_features})")
            
            # Tomar decisión
            if final_score > GLASSES_CONFIDENCE_THRESHOLD:
                return True, final_score
            elif final_score < 0.3:
                return False, final_score
            else:
                return None, final_score
                
        except Exception as e:
            print(f"❌ Error en detección de gafas OpenCV: {e}")
            return None, 0.0

    def detect_objects(self, frame):
        """Detección principal"""
        if TRANSFORMERS_AVAILABLE:
            result = self.detect_objects_detr(frame)
        elif YOLO_AVAILABLE:
            result = self.detect_objects_yolo(frame)
        else:
            print("❌ No hay modelos de detección disponibles")
            result = []
            
        return result

    def detect_objects_detr(self, frame):
        """Detección con DETR Transformer"""
        try:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            inputs = detr_processor(images=frame_rgb, return_tensors="pt")
            
            with torch.no_grad():
                outputs = detr_model(**inputs)
            
            target_sizes = torch.tensor([frame.shape[:2]])
            results = detr_processor.post_process_object_detection(
                outputs, target_sizes=target_sizes, threshold=0.3
            )
            
            detections = []
            for result in results:
                boxes = result["boxes"]
                scores = result["scores"]
                labels = result["labels"]
                
                for box, score, label in zip(boxes, scores, labels):
                    if score > CONFIDENCE_THRESHOLD:
                        x1, y1, x2, y2 = box.int().tolist()
                        class_id = self.DETR_CLASS_MAPPING.get(label.item(), -1)
                        
                        if class_id != -1:
                            class_name = self.get_class_name(class_id)
                            detection = {
                                'bbox': (x1, y1, x2, y2),
                                'confidence': score.item(),
                                'class_id': class_id,
                                'class_name': class_name,
                                'has_glasses': None,
                                'glasses_confidence': 0.0
                            }
                            detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"❌ Error en detección DETR: {e}")
            return []

    def detect_objects_yolo(self, frame):
        """Detección con YOLO (fallback)"""
        try:
            results = model(frame, verbose=False)
            detections = []
            
            for result in results[0].boxes:
                x1, y1, x2, y2 = map(int, result.xyxy[0])
                confidence = result.conf[0].item()
                class_id = int(result.cls[0].item())

                if confidence > CONFIDENCE_THRESHOLD:
                    detection = {
                        'bbox': (x1, y1, x2, y2),
                        'confidence': confidence,
                        'class_id': class_id,
                        'class_name': model.names[class_id],
                        'has_glasses': None,
                        'glasses_confidence': 0.0
                    }
                    detections.append(detection)
                    
            return detections
        except Exception as e:
            print(f"❌ Error en detección YOLO: {e}")
            return []

    def get_class_name(self, class_id):
        """Obtener nombre de clase"""
        class_names = {
            0: "Helmet",
            1: "No Vest", 
            2: "No Helmet",
            3: "Safety Vest"
        }
        return class_names.get(class_id, f"Class_{class_id}")

    def assign_tracking_ids(self, detections, frame_id):
        """Asignar IDs de seguimiento"""
        processed_detections = []

        for detection in detections:
            assigned = False
            for track_id, tracked_data in list(self.tracked_objects.items()):
                tracked_bbox = tracked_data[-1][1]  
                iou = self.calculate_iou(detection['bbox'], tracked_bbox)
                
                if iou > 0.3:
                    self.tracked_objects[track_id].append((frame_id, detection['bbox']))
                    detection['track_id'] = track_id
                    assigned = True
                    break
            
            if not assigned:
                self.object_counter += 1
                track_id = self.object_counter
                self.tracked_objects[track_id] = deque([(frame_id, detection['bbox'])])
                detection['track_id'] = track_id

            self.save_detection_to_db(detection)
            processed_detections.append(detection)

        return processed_detections

    def save_detection_to_db(self, detection):
        """Guardar detección en base de datos"""
        try:
            conn_local = sqlite3.connect('detections.db')
            cursor_local = conn_local.cursor()
            
            cursor_local.execute('''INSERT INTO detections 
                                (class_id, class_name, confidence, track_id, bbox, has_glasses, glasses_confidence, timestamp)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
                               (detection["class_id"], detection["class_name"], 
                                detection["confidence"], detection["track_id"], 
                                str(detection["bbox"]), detection.get("has_glasses"),
                                detection.get("glasses_confidence", 0.0),
                                datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
            conn_local.commit()
            cursor_local.close()
            conn_local.close()
        except Exception as e:
            print(f"❌ Error guardando en BD: {e}")

    async def stream_video(self):
        """Transmitir video en tiempo real con detección de gafas"""
        frame_id = 0
        print("🎥 ========== INICIANDO STREAMING DE VIDEO ==========")
        
        while self.active_connections and self.streaming:
            loop = asyncio.get_running_loop()
            try:
                if video_capture is None:
                    frame = await loop.run_in_executor(None, generate_test_frame, frame_id)
                    detections = []
                else:
                    ret, frame = await loop.run_in_executor(None, video_capture.read)
                    
                    if not ret:
                        print("❌ Error capturando frame")
                        frame = await loop.run_in_executor(None, generate_test_frame, frame_id)
                        detections = []
                    else:
                        if frame_id % INFERENCE_SKIP == 0:
                            detections = await loop.run_in_executor(None, self.detect_objects, frame)
                            detections = self.assign_tracking_ids(detections, frame_id)
                            self.last_detections = detections
                        else:
                            detections = self.last_detections

            except Exception as e:
                print(f"❌ Error en stream: {e}")
                frame = await loop.run_in_executor(None, generate_test_frame, frame_id)
                detections = []

            # 🔥 DETECCIÓN DE GAFAS PARA CADA OBJETO
            for detection in detections:
                track_id = detection.get('track_id')
                if track_id is not None:
                    # Verificar si es momento de revisar gafas para este track_id
                    last_check = self.last_glasses_check.get(track_id, 0)
                    if frame_id - last_check >= GLASSES_CHECK_EVERY:
                        print(f"👓 Revisando gafas para objeto {track_id}...")
                        
                        # Usar el método OpenCV para detección de gafas
                        has_glasses, glasses_conf = await loop.run_in_executor(
                            None, self.detect_glasses_opencv, frame, detection['bbox']
                        )
                        
                        detection['has_glasses'] = has_glasses
                        detection['glasses_confidence'] = glasses_conf
                        self.last_glasses_check[track_id] = frame_id
                        
                        # Mostrar resultado en consola
                        if has_glasses is True:
                            print(f"✅ OBJETO {track_id}: CON GAFAS (conf: {glasses_conf:.2f})")
                        elif has_glasses is False:
                            print(f"✅ OBJETO {track_id}: SIN GAFAS (conf: {glasses_conf:.2f})")
                        else:
                            print(f"❓ OBJETO {track_id}: INDETERMINADO (conf: {glasses_conf:.2f})")

            # DIBUJAR BOUNDING BOXES Y ANOTACIONES DE GAFAS
            for detection in detections:
                x1, y1, x2, y2 = detection['bbox']
                class_name = detection['class_name']
                confidence = detection['confidence']

                color = (0, 0, 255) if detection['class_id'] in [1, 2] else (0, 255, 0)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{class_name} ({confidence:.2f})"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # 🔥 MOSTRAR INFORMACIÓN DE GAFAS
                has_glasses = detection.get('has_glasses')
                glasses_conf = detection.get('glasses_confidence', 0.0)

                if has_glasses is not None:
                    if has_glasses is True:
                        glasses_text = f"👓 GAFAS ({glasses_conf:.2f})"
                        text_color = (0, 255, 255)  # Amarillo
                        bg_color = (0, 0, 0)        # Fondo negro
                    else:
                        glasses_text = f"❌ SIN GAFAS ({glasses_conf:.2f})"
                        text_color = (0, 165, 255)  # Naranja
                        bg_color = (0, 0, 0)        # Fondo negro
                    
                    # Calcular posición del texto
                    text_x = x1
                    text_y = y2 + 25
                    
                    # Fondo para el texto (mejor legibilidad)
                    text_size = cv2.getTextSize(glasses_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    cv2.rectangle(frame, 
                                 (text_x, text_y - text_size[1] - 5),
                                 (text_x + text_size[0] + 5, text_y + 5),
                                 bg_color, -1)
                    
                    # Texto de gafas
                    cv2.putText(frame, glasses_text, (text_x, text_y), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)

            # ENVIAR FRAME
            try:
                _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                frame_data = base64.b64encode(buffer).decode('utf-8')

                detected_classes = [d.get('class_name') for d in detections]
                message = json.dumps({
                    'frame': frame_data, 
                    'detected_objects': detections, 
                    'detected_classes': detected_classes
                })

                tasks = [connection.send(text_data=message) for connection in self.active_connections]
                await asyncio.gather(*tasks, return_exceptions=True)
                
            except Exception as e:
                print(f"❌ Error enviando frame: {e}")

            await asyncio.sleep(0.033)
            frame_id += 1

        print("📹 ========== STREAMING FINALIZADO ==========")




# 🔥 NUEVAS FUNCIONES PARA ANÁLISIS POR UPLOAD


def analyze_uploaded_image(image_path):
    """Analizar imagen subida"""
    try:
        print(f"🔍 DEBUG: Intentando cargar imagen desde - {image_path}")
        print(f"🔍 DEBUG: ¿Existe la ruta? - {os.path.exists(image_path)}")
        
        # Cargar imagen
        image = cv2.imread(image_path)
        print(f"🔍 DEBUG: Imagen cargada - {image is not None}")
        
        if image is None:
            print(f"❌ DEBUG: cv2.imread() retornó None")
            # Intentar ver permisos del archivo
            try:
                file_stats = os.stat(image_path)
                print(f"🔍 DEBUG: Permisos del archivo - {oct(file_stats.st_mode)}")
                print(f"🔍 DEBUG: Tamaño del archivo - {file_stats.st_size} bytes")
            except Exception as e:
                print(f"❌ DEBUG: Error al verificar archivo - {e}")
            
            return {'error': 'No se pudo cargar la imagen'}
        
        print(f"🔍 DEBUG: Dimensiones de la imagen - {image.shape}")
        
        if not UPLOAD_MODEL_AVAILABLE:
            print(f"❌ DEBUG: Modelo no disponible")
            return {'error': 'Modelo de detección no disponible'}
        
        # Redimensionar para procesamiento
        image = cv2.resize(image, (640, 480))
        print(f"🔍 DEBUG: Imagen redimensionada - {image.shape}")
        
        # Ejecutar detección
        print(f"🔍 DEBUG: Ejecutando detección YOLO...")
        results = upload_model(image, verbose=False)
        print(f"🔍 DEBUG: Detección completada")
        
        # Procesar detecciones
        detections = []
        for result in results[0].boxes:
            x1, y1, x2, y2 = map(int, result.xyxy[0])
            confidence = result.conf[0].item()
            class_id = int(result.cls[0].item())
            class_name = upload_model.names[class_id]
            
            detection = {
                'bbox': [x1, y1, x2, y2],
                'confidence': round(confidence, 3),
                'class_id': class_id,
                'class_name': class_name
            }
            detections.append(detection)
        
        print(f"🔍 DEBUG: {len(detections)} detecciones encontradas")
        
        # Analizar seguridad
        safety_analysis = analyze_safety_compliance(detections)
        
        return {
            'detections': detections,
            'safety_analysis': safety_analysis,
            'image_size': image.shape[:2]
        }
        
    except Exception as e:
        print(f"❌ DEBUG: Excepción en analyze_uploaded_image - {str(e)}")
        import traceback
        traceback.print_exc()
        
        return {'error': f'Error analizando imagen: {str(e)}'}