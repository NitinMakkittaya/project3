from celery import Celery
import time
import os
from reportlab.pdfgen import canvas
from logic import fetch_weather, predict_risk_ml

# Connects to local Redis server
celery = Celery('tasks', broker='redis://localhost:6379/0', backend='redis://localhost:6379/0')

@celery.task(bind=True)
def generate_pdf_async(self, site_dict):
    """Background task to generate PDF."""
    self.update_state(state='PROCESSING', meta={'status': 'Compiling Data...'})
    
    site_name = site_dict['name']
    weather = fetch_weather(site_dict['lat'], site_dict['lon'])
    risk, _ = predict_risk_ml(weather, site_dict)
    
    # Simulate heavy processing delay for demonstration
    time.sleep(3) 
    
    filename = f"{site_name.replace(' ', '_')}_report.pdf"
    filepath = os.path.join("static", "uploads", filename)
    
    c = canvas.Canvas(filepath)
    c.drawString(100, 750, f"Official Climate Report: {site_name}")
    c.drawString(100, 730, f"AI Predicted Risk Level: {risk}")
    c.drawString(100, 710, f"Temperature: {weather['temperature']} °C")
    c.drawString(100, 690, f"Precipitation: {weather['precipitation']} mm")
    c.drawString(100, 650, "Generated asynchronously via Celery Task Queue.")
    c.save()
    
    return {'status': 'Complete', 'file_url': f"/static/uploads/{filename}"}