# app1/urls.py
from django.urls import path
from app1 import views

urlpatterns = [
    path('', views.ppe_detection, name='ppe_detection'),  # Página principal
    path('detections/', views.detection_list, name='detection_list'),  # Registros
    path('fetch-detections/', views.fetch_detections, name='fetch_detections'),  # API registros
    
    # URLs para análisis
    path('analisis/', views.analysis_dashboard, name='analysis_dashboard'),  # Dashboard de análisis
    path('chat-seguridad/', views.chat_analysis, name='chat_analysis'),  # Chat de análisis
    # ELIMINA esta línea: path('analizar-imagen/', views.analyze_upload, name='analyze_upload'),
]