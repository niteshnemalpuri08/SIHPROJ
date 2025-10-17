# risk_analysis_backend.py

from flask import Flask, request, jsonify, render_template, Response, g
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.linear_model import LinearRegression
import sqlite3
import json
from datetime import datetime, date, timedelta
import os
from werkzeug.utils import secure_filename
import io
import joblib

from dotenv import load_dotenv
from sendgrid import SendGridAPIClient
from sendgrid.helpers.mail import Mail
import google.generativeai as genai

## NEW FEATURE: Scheduler ##
from flask_apscheduler import APScheduler
# ## END NEW FEATURE ##

load_dotenv()

app = Flask(__name__, static_folder='static', template_folder='.')
CORS(app)

# --- Configuration ---
DATABASE = 'student_risk.db'
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Centralized file path constants
MODEL_PATH = 'risk_model.joblib'
SCALER_PATH = 'scaler.joblib'
MODEL_COLUMNS_PATH = 'model_columns.joblib'
PERFORMANCE_METRICS_PATH = 'model_performance.json'

SENDGRID_API_KEY = os.getenv("SENDGRID_API_KEY")
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# --- Database Management ---
def get_db():
    if 'db' not in g:
        g.db = sqlite3.connect(DATABASE, detect_types=sqlite3.PARSE_DECLTYPES)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON;")
    return g.db

@app.teardown_appcontext
def close_db(e=None):
    db = g.pop('db', None)
    if db is not None:
        db.close()

def init_db():
    with app.app_context():
        db = get_db()
        with app.open_resource('schema.sql', mode='r') as f:
            db.cursor().executescript(f.read())
        db.commit()

# --- Student Risk Analyzer Class ---
class StudentRiskAnalyzer:
    def __init__(self):
        self.model = None # Note: The pre-trained model logic is kept but primary prediction is now AI-based
        self.risk_weights = {'attendance': 0.35, 'academic_performance': 0.40, 'fee_status': 0.15, 'backlogs': 0.10}
    
    def calculate_risk_score_rule_based(self, student_data):
        # This is now primarily a fallback method.
        attendance = student_data.get('attendance_percentage') or 0
        grade = student_data.get('average_grade') or 0
        backlogs = student_data.get('backlogs') or 0
        
        scores = {
            'attendance': max(0, (60 - attendance) / 60) * self.risk_weights['attendance'],
            'academics': max(0, (40 - grade) / 40) * self.risk_weights['academic_performance'],
            'fees': (0 if student_data.get('fee_status', 'paid') == 'paid' else 1) * self.risk_weights['fee_status'],
            'backlogs': min(1, backlogs / 5) * self.risk_weights['backlogs']
        }
        
        risk_score = sum(scores.values())
        
        # ## NEW FEATURE: Risk Factor Breakdown (Explainability) ##
        # Generate a simple explanation for the rule-based system
        primary_factor = max(scores, key=scores.get)
        explanation = f"Risk driven by rule-based model. Primary factor: {primary_factor.replace('_', ' ').title()}."
        # ## END NEW FEATURE ##

        risk_level = 'LOW'
        if risk_score >= 0.7: risk_level = 'HIGH'
        elif risk_score >= 0.4: risk_level = 'MEDIUM'
        
        return risk_level, min(1.0, risk_score), explanation

    def predict_risk_level_ai(self, student_data):
        if not GEMINI_API_KEY:
            print("AI not configured, falling back to rules.")
            return self.calculate_risk_score_rule_based(student_data)

        profile_summary = f"""
        - Attendance: {student_data.get('attendance_percentage', 'N/A')}%
        - Average Grade: {student_data.get('average_grade', 'N/A')}
        - Backlogs: {student_data.get('backlogs', 'N/A')}
        - Fee Status: {student_data.get('fee_status', 'N/A')}
        """
        
        # ## NEW FEATURE: Risk Factor Breakdown (Explainability) ##
        # The prompt is updated to request a JSON object with score and explanation.
        prompt = f"""
        Analyze the academic profile of a student:
        {profile_summary}
        
        Based on this data, perform two tasks:
        1. Calculate a numerical risk score from 0.0 (low risk) to 1.0 (high risk).
        2. Write a brief, one-sentence explanation for this risk score, identifying the primary contributing factors.

        Respond with ONLY a valid JSON object in the format:
        {{"risk_score": <float>, "explanation": "<string>"}}
        """
        # ## END NEW FEATURE ##
        
        try:
            model = genai.GenerativeModel('gemini-1.5-flash')
            response = model.generate_content(prompt)
            cleaned_response = response.text.strip().replace('```json', '').replace('```', '')
            result = json.loads(cleaned_response)
            
            risk_score = float(result.get('risk_score', 0))
            explanation = result.get('explanation', "AI analysis complete.")

            risk_level = 'LOW'
            if risk_score >= 0.7: risk_level = 'HIGH'
            elif risk_score >= 0.4: risk_level = 'MEDIUM'

            return risk_level, risk_score, explanation
        except Exception as e:
            print(f"Error during AI prediction, falling back to rules. Error: {e}")
            return self.calculate_risk_score_rule_based(student_data)

risk_analyzer = StudentRiskAnalyzer()

# ... (Existing code like log_activity, reset_db, init_db, train_model_endpoint remains largely the same) ...
def log_activity(activity_type, description, status='INFO'):
    db = get_db()
    db.execute('''INSERT INTO activity_log (activity_type, description, status, created_at)
                  VALUES (?, ?, ?, ?)''', (activity_type, description, status, datetime.now()))
    db.commit()

# --- Scheduler Setup ---
## NEW FEATURE: Scheduler ##
class Config:
    SCHEDULER_API_ENABLED = True

app.config.from_object(Config())
scheduler = APScheduler()

def send_scheduled_risk_alerts():
    """Job to automatically communicate with guardians of high-risk students."""
    with app.app_context():
        print(f"Running scheduled risk alert job at {datetime.now()}...")
        db = get_db()
        # Find students with high risk who haven't been contacted in the last 7 days
        seven_days_ago = datetime.now() - timedelta(days=7)
        high_risk_students = db.execute('''
            SELECT s.* FROM students s
            LEFT JOIN (
                SELECT student_id, MAX(sent_at) as last_sent FROM communications
                WHERE type = 'AUTO_ALERT' GROUP BY student_id
            ) c ON s.student_id = c.student_id
            WHERE s.risk_level = 'HIGH' AND (c.last_sent IS NULL OR c.last_sent < ?)
        ''', (seven_days_ago,)).fetchall()

        if not high_risk_students:
            log_activity('SCHEDULER_RUN', 'No new high-risk students needed alerts.', 'SUCCESS')
            return

        for student in high_risk_students:
            message = f"Dear {student['parent_name']}, this is an automated alert from the institution. We've noticed some risk indicators for {student['name']} and would like to schedule a meeting. Please contact us at your earliest convenience."
            recipient = student['parent_phone'] or student['email']
            
            # For this implementation, we will log it instead of sending a real message
            # to prevent spam and dependency on live keys.
            # In a real scenario, you would uncomment the send_real_communication call.
            # send_real_communication('AUTO_ALERT', recipient, message)
            
            db.execute('''
                INSERT INTO communications (student_id, type, recipient, message, status, sent_at)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (student['student_id'], 'AUTO_ALERT', recipient, message, 'LOGGED_BY_SCHEDULER', datetime.now()))
        
        db.commit()
        log_activity('SCHEDULER_RUN', f'Scheduler logged {len(high_risk_students)} automated alerts.', 'SUCCESS')

scheduler.init_app(app)
scheduler.start()

# Schedule the job to run daily at 10:00 AM
if not scheduler.get_job('daily_risk_alert_job'):
    scheduler.add_job(id='daily_risk_alert_job', func=send_scheduled_risk_alerts, trigger='cron', hour=10)

@app.route('/api/scheduler/status', methods=['GET'])
def get_scheduler_status():
    job = scheduler.get_job('daily_risk_alert_job')
    if not job:
        return jsonify({'status': 'Not scheduled', 'next_run': None})
    return jsonify({
        'status': 'paused' if not job.next_run_time else 'running',
        'next_run': job.next_run_time.isoformat() if job.next_run_time else None
    })

@app.route('/api/scheduler/trigger', methods=['POST'])
def trigger_scheduler_job():
    scheduler.run_job('daily_risk_alert_job')
    return jsonify({'message': 'Scheduler job triggered manually.'})
## END NEW FEATURE ##


@app.route('/')
def index():
    return render_template('student_risk_ui.html')
    
# ... (get_students remains the same) ...

@app.route('/api/upload', methods=['POST'])
def upload_file():
    ## NEW FEATURE: Multi-spreadsheet auto-merge ##
    if 'files[]' not in request.files: return jsonify({'error': 'No files provided'}), 400
    files = request.files.getlist('files[]')
    if not files or files[0].filename == '': return jsonify({'error': 'No files selected'}), 400
    
    try:
        all_dfs = []
        for file in files:
            if file and file.filename.endswith('.csv'):
                df = pd.read_csv(io.StringIO(file.stream.read().decode('utf-8', errors='ignore')))
                all_dfs.append(df)
            else:
                return jsonify({'error': f"Invalid file format: {file.filename}. Please upload CSV files only."}), 400

        if not all_dfs: return jsonify({'error': 'No valid dataframes to process'}), 400
        
        # Merge dataframes
        merged_df = all_dfs[0]
        if len(all_dfs) > 1:
            for i in range(1, len(all_dfs)):
                # Normalize column names for merging (student_id, Student_ID, etc.)
                for df in [merged_df, all_dfs[i]]:
                    for col in df.columns:
                        if 'student' in col.lower() and 'id' in col.lower():
                            df.rename(columns={col: 'student_id'}, inplace=True)

                if 'student_id' not in all_dfs[i].columns:
                    return jsonify({'error': f"File {files[i].filename} is missing the 'student_id' column required for merging."}), 400
                
                merged_df = pd.merge(merged_df, all_dfs[i], on='student_id', how='outer')

        processed_records, _ = process_csv_data(merged_df)
        run_risk_analysis_internal()
        log_activity('DATA_UPLOAD', f"Processed {len(processed_records)} records from {len(files)} merged files.", 'SUCCESS')
        return jsonify({'message': f'Successfully processed {len(processed_records)} records from {len(files)} files. Analysis complete.'})
    except Exception as e:
        log_activity("DATA_UPLOAD_FAILED", str(e), "ERROR")
        return jsonify({'error': f'Error processing files: {str(e)}'}), 500
    ## END NEW FEATURE ##


# ... (cleanup_old_students and process_csv_data remain the same) ...

def run_risk_analysis_internal():
    db = get_db()
    students = db.execute('SELECT * FROM students').fetchall()
    updates, history_logs, alerts = [], [], []
    analysis_date = datetime.now().date()
    for student in students:
        student_data = dict(student)
        # ## MODIFIED to use AI prediction as primary method ##
        risk_level, risk_score, risk_explanation = risk_analyzer.predict_risk_level_ai(student_data)
        
        # ## MODIFIED to include risk_explanation in the update ##
        updates.append((risk_level, risk_score, risk_explanation, datetime.now(), student['student_id']))
        history_logs.append((student['student_id'], risk_score, analysis_date))

        if risk_level == 'HIGH' and risk_score > 0.8:
            existing = db.execute("SELECT id FROM alerts WHERE student_id = ? AND alert_type = ? AND status = 'ACTIVE'", 
                                  (student['student_id'], 'CRITICAL_RISK')).fetchone()
            if not existing:
                alerts.append((student['student_id'], 'CRITICAL_RISK', f'Critical risk detected for {student["name"]}.',
                               'HIGH', 'ACTIVE', datetime.now()))
    if updates:
        # ## MODIFIED SQL for new column ##
        db.executemany('UPDATE students SET risk_level=?, risk_score=?, risk_explanation=?, last_updated=? WHERE student_id=?', updates)
    if history_logs: db.executemany('INSERT INTO risk_history (student_id, risk_score, analysis_date) VALUES (?,?,?)', history_logs)
    if alerts: db.executemany('INSERT INTO alerts (student_id, alert_type, message, priority, status, created_at) VALUES (?,?,?,?,?,?)', alerts)
    db.commit()
    if len(students) > 0: log_activity('ANALYSIS_RUN', f"Analyzed {len(students)} students.", 'SUCCESS')
    return {'message': 'Risk analysis completed', 'students_analyzed': len(students), 'alerts_created': len(alerts)}

# ... (rest of the file remains the same until main execution block) ...

if __name__ == '__main__':
    if not os.path.exists(DATABASE):
        print("Database not found. Creating a new one...")
        init_db()
        print("Database created successfully.")
    print("Student Risk Analysis System starting...")
    app.run(debug=True, host='0.0.0.0', port=5000)