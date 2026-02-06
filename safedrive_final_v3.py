import streamlit as st
import pandas as pd
import joblib
import sqlite3
import hashlib
import time
import os
import plotly.express as px

# --- 1. DATABASE SETUP ---
def create_usertable():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('CREATE TABLE IF NOT EXISTS userstable(username TEXT, password TEXT, contact TEXT)')
    conn.commit()
    conn.close()

def make_hashes(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

def login_user(username, password):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('SELECT * FROM userstable WHERE username =? AND password =?', (username, password))
    data = c.fetchall()
    conn.close()
    return data

def add_userdata(username, password, contact):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('INSERT INTO userstable(username, password, contact) VALUES (?,?,?)', (username, password, contact))
    conn.commit()
    conn.close()

# --- 2. UI CONFIG ---
st.set_page_config(page_title="SafeDrive AI Pro", layout="wide")

def main():
    create_usertable()
    
    # HEADING - Always Visible
    st.markdown("<h1 style='text-align: center;'>🚗 Real-Time Driver Behavior Monitoring System</h1>", unsafe_allow_html=True)
    st.markdown("---")

    st.sidebar.title("Settings")
    menu = ["Login", "Register"]
    choice = st.sidebar.selectbox("Navigation", menu)

    if choice == "Register":
        st.subheader("Create New Account")
        new_user = st.text_input("Username")
        new_contact = st.text_input("Contact (Email/Phone)")
        new_password = st.text_input("Password", type='password')
        if st.button("Signup"):
            add_userdata(new_user, make_hashes(new_password), new_contact)
            st.success("Registration Successful! Switch to Login.")

    elif choice == "Login":
        username = st.sidebar.text_input("Username")
        password = st.sidebar.text_input("Password", type='password')
        
        if st.sidebar.checkbox("Login"):
            if login_user(username, make_hashes(password)):
                st.sidebar.success(f"Welcome {username}")
                
                csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
                selected_file = st.sidebar.selectbox("Select Data File", csv_files)
                sim_speed = st.sidebar.slider("Simulation Speed (sec)", 0.1, 2.0, 0.5)

                col1, col2 = st.columns([1, 2])
                with col1:
                    st.subheader("Current Status")
                    start_btn = st.button("Start Monitoring")
                    status_placeholder = st.empty()
                    export_placeholder = st.empty()

                with col2:
                    st.subheader("Sensor Activity (Acceleration)")
                    chart_placeholder = st.empty()

                if start_btn:
                    try:
                        # Load Model and Scaler
                        model = joblib.load('driver_model.pkl')
                        scaler = joblib.load('scaler.pkl')
                        
                        df = pd.read_csv(selected_file)
                        
                        # AI Column Alignment
                        model_features = scaler.feature_names_in_
                        X_test = df[model_features] if all(col in df.columns for col in model_features) else df
                        
                        history_log = []
                        wave_data = []

                        for i in range(len(X_test)):
                            row = X_test.iloc[[i]]
                            
                            # AI Prediction
                            scaled_row = scaler.transform(row)
                            pred = model.predict(scaled_row)[0]
                            
                            labels = {1: "Safe ✅", 2: "Sudden Brake ⚠️", 3: "Sudden Accel ⚠️", 4: "Swerve ⚠️"}
                            current_status = labels.get(pred, "Unknown")
                            history_log.append({"Row": i, "Status": current_status})

                            # 1. Update Status Box
                            if pred == 1:
                                status_placeholder.success(f"Driver Status: {current_status}")
                            else:
                                status_placeholder.error(f"ALERT: {current_status} Detected!")
                                st.toast(f"Critical: {current_status}")

                            # 2. WAVE LOGIC (Straight line fix)
                            # Index 2 or 3 usually has moving sensor data (Acceleration)
                            sensor_val = df.iloc[i, 2] 
                            wave_data.append(sensor_val)
                            
                            # Plotly Wave Graph
                            fig = px.line(
                                x=list(range(len(wave_data[-40:]))), 
                                y=wave_data[-40:], 
                                title="Live Sensor Waves (Acceleration)",
                                labels={'x': 'Time Step', 'y': 'G-Force'}
                            )
                            # Auto-adjust Y-axis to see waves better
                            fig.update_yaxes(autorange=True)
                            chart_placeholder.plotly_chart(fig, use_container_width=True, key=f"mon_{i}")
                            
                            time.sleep(sim_speed)

                        st.success("Simulation Completed!")
                        # Export Final Report
                        report_df = pd.DataFrame(history_log)
                        export_placeholder.download_button("Export Final Report", report_df.to_csv(index=False), "driving_report.csv", "text/csv")
                    
                    except Exception as e:
                        st.error(f"Error: {e}. Tip: Run 'python train.py' once.")

if __name__ == '__main__':
    main()