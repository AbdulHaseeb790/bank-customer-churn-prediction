import streamlit as st
import pickle
import numpy as np

def main():
    st.set_page_config(page_title="Customer Churn Prediction", layout="centered")
    
    st.title("Customer Churn Prediction")
    st.write("Determine whether a customer is likely to churn or not.")
    
    # 1. Load pipeline.pkl using pickle
    pipeline_path = "pipeline.pkl"
    try:
        with open(pipeline_path, 'rb') as file:
            pipeline = pickle.load(file)
            
        # 2. Extract model and scaler
        if isinstance(pipeline, dict):
            model = pipeline.get('model')
            scaler = pipeline.get('scaler')
        elif isinstance(pipeline, (list, tuple)):
            model = pipeline[0]
            scaler = pipeline[1]
        else:
            st.error("Could not parse model and scaler from pipeline.pkl. Please ensure it contains both.")
            return
            
    except FileNotFoundError:
        st.error(f"Error: Could not find '{pipeline_path}'. Please make sure it is in the same directory as this script.")
        return
    except Exception as e:
        st.error(f"Error loading {pipeline_path}: {e}")
        return

    # 3. Take user inputs for all required features using Streamlit input boxes
    st.subheader("Customer Information")
    
    col1, col2 = st.columns(2)
    with col1:
        credit_score = st.number_input("Credit Score", value=600, min_value=300, max_value=850)
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age", value=30, min_value=18, max_value=100)
        balance = st.number_input("Account Balance", value=0.0, format="%.2f")
        credit_card = st.selectbox("Has Credit Card", ["Yes", "No"], index=0)
    with col2:
        country = st.selectbox("Country", ["France", "Germany", "Spain"])
        tenure = st.number_input("Tenure (Years)", value=3, min_value=0, max_value=10)
        products_number = st.number_input("Number of Products", value=1, min_value=1, max_value=4)
        active_member = st.selectbox("Active Member", ["Yes", "No"], index=0)
        estimated_salary = st.number_input("Estimated Salary", value=50000.0, format="%.2f")

    # Include a predict button
    st.markdown("---")
    if st.button("Predict 🔮", use_container_width=True):
        # Apply encoding
        # gender -> Male=1, Female=0
        gender_encoded = 1 if gender == "Male" else 0
        
        # country -> France=0, Germany=1, Spain=2
        if country == "France":
            country_encoded = 0
        elif country == "Germany":
            country_encoded = 1
        else:
            country_encoded = 2
            
        credit_card_encoded = 1 if credit_card == "Yes" else 0
        active_member_encoded = 1 if active_member == "Yes" else 0
        
        # Convert input to numpy array in correct order
        # Order: credit_score, country, gender, age, tenure, balance, products_number, credit_card, active_member, estimated_salary
        input_list = [
            credit_score, 
            country_encoded, 
            gender_encoded, 
            age, 
            tenure, 
            balance, 
            products_number, 
            credit_card_encoded, 
            active_member_encoded, 
            estimated_salary
        ]
        
        input_array = np.array([input_list])
        
        try:
            # Apply scaler.transform() on inputs
            scaled_input = scaler.transform(input_array)
            
            # Use model.predict() for prediction
            prediction = model.predict(scaled_input)[0]
            
            # Show result
            if prediction == 1:
                st.error("🚨 **Prediction: Customer will churn**")
            elif prediction == 0:
                st.success("✅ **Prediction: Customer will not churn**")
            else:
                st.warning(f"Unexpected prediction output: {prediction}")
                
        except ValueError as ve:
            st.error(f"Prediction error (ValueError): {ve}")
            st.info("Check if your input feature count matches the model's training data.")
        except Exception as e:
            st.error(f"Prediction error: {e}")

if __name__ == "__main__":
    main()
