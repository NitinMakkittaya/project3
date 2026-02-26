from flask import Flask, render_template, request, redirect, url_for, jsonify
from flask_login import LoginManager, login_user, login_required, logout_user, current_user
import concurrent.futures
import os
from werkzeug.utils import secure_filename

from models import db, User, Site
from tasks import generate_pdf_async
from cv_engine import analyze_site_image  # <-- UPDATED IMPORT
import logic

app = Flask(__name__)
app.config['SECRET_KEY'] = 'archaeo-secret-vtu-5thsem'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///archaeo.db'
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

def process_site_data(site):
    site_dict = {'name': site.name, 'lat': site.lat, 'lon': site.lon, 'soil_type': site.soil_type, 'elevation': site.elevation}
    weather = logic.fetch_weather(site.lat, site.lon)
    risk, color = logic.predict_risk_ml(weather, site_dict)
    return {**site_dict, 'weather': weather, 'risk': risk, 'color': color}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user = User.query.filter_by(username=request.form['username']).first()
        if user and user.check_password(request.form['password']):
            login_user(user)
            return redirect(url_for('dashboard'))
        return render_template('login.html', error="Invalid credentials")
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

@app.route('/dashboard', methods=['GET', 'POST'])
@login_required
def dashboard():
    if current_user.role != 'admin':
        return "Access Denied. Admins only.", 403
    
    if request.method == 'POST':
        new_site = Site(name=request.form['name'], lat=float(request.form['lat']), lon=float(request.form['lon']), soil_type=request.form['soil_type'], elevation=int(request.form['elevation']))
        db.session.add(new_site)
        db.session.commit()
    
    sites = Site.query.all()
    return render_template('dashboard.html', sites=sites)

# --- ADD THIS RIGHT BELOW YOUR DASHBOARD ROUTE ---
@app.route('/delete_site/<int:site_id>', methods=['POST'])
@login_required
def delete_site(site_id):
    if current_user.role != 'admin':
        return "Access Denied. Admins only.", 403
    
    site_to_delete = Site.query.get_or_404(site_id)
    try:
        db.session.delete(site_to_delete)
        db.session.commit()
        return redirect(url_for('dashboard'))
    except Exception as e:
        return f"There was a problem deleting that site: {e}"

@app.route('/live')
def live_feed():
    sites = Site.query.all()
    with concurrent.futures.ThreadPoolExecutor() as executor:
        site_data = list(executor.map(process_site_data, sites))
    return render_template('live.html', sites=site_data)

@app.route('/summary')
def summary():
    sites = Site.query.all()
    with concurrent.futures.ThreadPoolExecutor() as executor:
        site_data = list(executor.map(process_site_data, sites))
    map_html = logic.create_map(site_data)
    return render_template('summary.html', sites=site_data, map_html=map_html)

@app.route('/heritage', methods=['GET', 'POST'])
def heritage():
    report = None
    if request.method == 'POST':
        try:
            lat, lon = float(request.form.get('lat')), float(request.form.get('lon'))
            material, site_name = request.form.get('material'), request.form.get('site_name')
            
            weather = logic.fetch_weather(lat, lon)
            analysis = logic.calculate_heritage_risk(weather, material)
            baseline = logic.get_historical_baseline(lat, lon)
            
            anomaly = f"{analysis['t_max'] - baseline:+.1f}°C" if baseline is not None else None
                
            report = {
                "site": site_name, "material": material.replace('_', ' ').title(), 
                "analysis": analysis, "baseline": baseline, "anomaly": anomaly
            }
        except Exception as e:
            return render_template('heritage.html', error=str(e))
    return render_template('heritage.html', report=report)

# ==========================================
# UPDATED COMPUTER VISION ROUTE
# ==========================================
@app.route('/cv_analysis', methods=['GET', 'POST'])
def cv_analysis():
    result = None
    if request.method == 'POST' and 'image' in request.files:
        file = request.files['image']
        if file.filename != '':
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Call the updated CV Engine function
            site_data, out_path = analyze_site_image(filepath, filename, app.config['UPLOAD_FOLDER'])
            
            if site_data and "error" not in site_data:
                damage_pct = site_data['crack_damage_percentage']
                discoloration_pct = site_data['discoloration_percentage']
                roughness = site_data['weathering_roughness_score']
                
                # Severity based on structural fissures
                severity = "CRITICAL" if damage_pct > 5 else "MODERATE" if damage_pct > 2 else "SAFE"
                
                result = {
                    "original": filename, 
                    "analyzed": 'analyzed_' + filename, 
                    "damage": damage_pct, 
                    "discoloration": discoloration_pct,
                    "roughness": roughness,
                    "severity": severity
                }
    return render_template('cv_analysis.html', result=result)
# ==========================================

@app.route('/request_pdf/<site_name>')
def request_pdf(site_name):
    site = Site.query.filter_by(name=site_name).first()
    if not site: return jsonify({"error": "Site not found"}), 404
    
    site_dict = {'name': site.name, 'lat': site.lat, 'lon': site.lon, 'soil_type': site.soil_type, 'elevation': site.elevation}
    task = generate_pdf_async.apply_async(args=[site_dict])
    return jsonify({"task_id": task.id}), 202

@app.route('/task_status/<task_id>')
def task_status(task_id):
    task = generate_pdf_async.AsyncResult(task_id)
    if task.state == 'PENDING': return jsonify({"state": task.state, "status": "Pending..."})
    elif task.state != 'FAILURE': return jsonify({"state": task.state, "result": task.info})
    return jsonify({"state": task.state, "status": str(task.info)})

def setup_database():
    with app.app_context():
        db.create_all()
        if not User.query.filter_by(username='admin').first():
            u = User(username='admin', role='admin')
            u.set_password('admin123')
            db.session.add(u)
        
        # Add default sites if empty
        if Site.query.count() == 0:
            default_sites = [
                Site(name="Hampi Chariot", lat=15.3350, lon=76.4600, soil_type="sandy", elevation=467),
                Site(name="Taj Mahal", lat=27.1751, lon=78.0421, soil_type="loamy", elevation=171)
            ]
            db.session.bulk_save_objects(default_sites)
        db.session.commit()

if __name__ == '__main__':
    setup_database()
    app.run(debug=True, port=5000, threaded=True)