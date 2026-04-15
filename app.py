from flask import Flask, render_template, request
import os
import joblib
import pandas as pd

app = Flask(__name__)

# --- FUNGSI MEMUAT MODEL AI ---
def load_model():
    # Menggunakan model 7 fitur yang baru
    MODEL_PATH = "model/model_prediksi_7_fitur.pkl" 
    try:
        model = joblib.load(MODEL_PATH)
        return model
    except FileNotFoundError:
        print(f"Error: Model file not found at {MODEL_PATH}")
        return None

model = load_model()

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/dashboard')
def get_dashboard():
    return render_template('dashboard_view.html')

# --- HALAMAN FORM PREDIKSI ---
@app.route('/predict', methods=['GET', 'POST'])
def predict_view():
    prediction = None

    if request.method == "POST":
        # 1. Ambil ketujuh input dari form HTML
        age = int(request.form.get('Age', 0))
        monthly_income = int(request.form.get('MonthlyIncome', 0))
        overtime_input = request.form.get('OverTime', 'No')
        total_working_years = int(request.form.get('TotalWorkingYears', 0))
        years_at_company = int(request.form.get('YearsAtCompany', 0))
        distance_from_home = int(request.form.get('DistanceFromHome', 0))
        job_satisfaction = int(request.form.get('JobSatisfaction', 3))
        
        # 2. Encode teks jadi angka
        overtime_encoded = 1 if overtime_input == 'Yes' else 0

        if model is not None:
            # 3. Susun sesuai urutan fitur di Colab
            df_input = pd.DataFrame([{
                'Age': age, 
                'MonthlyIncome': monthly_income, 
                'OverTime': overtime_encoded,
                'TotalWorkingYears': total_working_years,
                'YearsAtCompany': years_at_company,
                'DistanceFromHome': distance_from_home,
                'JobSatisfaction': job_satisfaction
            }])
            
            # 4. Prediksi
            pred = model.predict(df_input)[0]
            
            if pred == 1:
                prediction = "Karyawan Berisiko Keluar (Yes)"
            else:
                prediction = "Karyawan Kemungkinan Bertahan (No)"
        else:
            prediction = "Gagal memuat model .pkl"

    return render_template("predict_view.html", prediction=prediction)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port, debug=True)