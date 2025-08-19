import numpy as np
from math import e
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans 
import pandas as pd
import streamlit as st


# FRONTEND
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global Styles */
    .stApp {
        background: white;
        font-family: 'Inter', sans-serif;
    }
    
    /* Main content area */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        background-color: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        backdrop-filter: blur(10px);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
        margin: 1rem;
    }
    
    /* Header styles */
    .app-header {
        background: #11998e;
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(17, 153, 142, 0.3);
    }

    .app-title {
        color: white;
        font-size: 28px;
        font-weight: 700;
        margin-bottom: 8px;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
    }
    
    .app-subtitle {
        color: rgba(255, 255, 255, 0.9);
        font-size: 16px;
        font-weight: 400;
    }
    
    /* Card containers */
    [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlock"] {
        background: #ffffff;
        padding: 1.5rem;
        border-radius: 15px;
        border: 1px solid rgba(17, 153, 142, 0.1);
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.05);
    }
    
    /* Input field styles */
    .stNumberInput > div > div > input {
        background: #ffffff;
        border: 2px solid #a7f3d0;
        border-radius: 10px;
        color: #2d3748;
        font-size: 14px;
        padding: 12px 16px;
    }
    
    .stNumberInput > div > div > input:focus {
        border-color: #11998e;
        box-shadow: 0 0 0 3px rgba(17, 153, 142, 0.1);
        outline: none;
    }
    
    .stSelectbox > div > div > div {
        background: #ffffff;
        border: 2px solid #a7f3d0;
        border-radius: 10px;
    }
    
    .stSelectbox > div > div > div:hover {
        border-color: #11998e;
    }
    
    /* Labels */
    .stNumberInput label, .stSelectbox label {
        color: #4a5568;
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 8px;
    }
    
    /* Section headers */
    .section-header {
        color: #2d3748;
        font-size: 18px;
        font-weight: 700;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 12px 0;
        border-bottom: 2px solid rgba(17, 153, 142, 0.1);
    }
    
    .section-icon {
        color: #11998e;
        font-size: 20px;
    }
    
    /* Financial summary styles */
    .financial-summary {
        background: #11998e;
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 1rem;
    }
    
    .financial-item {
        display: flex;
        justify-content: space-between;
        margin-bottom: 12px;
        font-size: 15px;
        font-weight: 500;
    }
    
    .financial-value {
        font-weight: 700;
    }
    
    /* Risk assessment styles */
    .risk-container {
        background: #ff6b6b;
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 25px rgba(238, 90, 82, 0.3);
    }
    
    .risk-card {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(10px);
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 1rem;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .risk-score {
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 8px;
    }
    
    .risk-label {
        font-size: 14px;
        font-weight: 500;
        opacity: 0.9;
    }
    
    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .status-badge.low {
        background: #10b981;
        color: white;
    }
    
    .status-badge.moderate {
        background: #f59e0b;
        color: white;
    }
    
    .status-badge.high {
        background: #ef4444;
        color: white;
    }
    
    /* Investment recommendation styles */
    .investment-container {
        background: #10b981;
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 25px rgba(16, 185, 129, 0.3);
    }
    
    .recommendation-card {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(10px);
        padding: 1.2rem;
        border-radius: 12px;
        margin-top: 1rem;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    /* Client segmentation styles */
    .segmentation-container {
        background: #8b5cf6;
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 25px rgba(139, 92, 246, 0.3);
    }
    
    .segmentation-card {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(10px);
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    /* Loan approval styles */
    .approval-container {
        background: #06b6d4;
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 25px rgba(6, 182, 212, 0.3);
    }
    
    .approval-card {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(10px);
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    /* Button styles */
    .stButton > button {
        background: #11998e !important;
        color: white !important;
        border-radius: 12px !important;
        padding: 0.75rem 2rem !important;
        border: none !important;
        font-weight: 600 !important;
        font-size: 16px !important;
        width: 100% !important;
    }
    
    .stButton > button:hover {
        background: #0f8776 !important;
    }
    
    /* Form container */
    .stForm {
        background: #ffffff;
        border-radius: 15px;
        padding: 1.5rem;
        border: 1px solid rgba(17, 153, 142, 0.1);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.05);
    }
    
    /* Divider */
    .custom-divider {
        border: none;
        height: 2px;
        background: #11998e;
        margin: 2rem 0;
        border-radius: 1px;
    }
    
    /* Text styling */
    h1, h2, h3, h4, h5, h6 {
        color: #2d3748;
        font-weight: 700;
    }
    
    p, div, span {
        color: #4a5568;
        font-weight: 500;
    }
    
    /* Success message */
    .stAlert > div {
        background: #10b981;
        color: white;
        border-radius: 12px;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

# Load and prepare data
df = pd.read_csv(r"c:/Users/sriji/Desktop/Projects/CS/credit_score.csv")
x = df[["INCOME","SAVINGS","DEBT"]].values
y = df["CREDIT_SCORE"].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(x)

model = xgb.XGBRegressor(n_estimators=1000, max_depth=3, learning_rate=0.1, random_state=42)
model.fit(X_scaled, y)

st.set_page_config(
    page_title="Smart Credit Risk & Investment Analyzer", 
    page_icon="💰", 
    layout="wide"
)

st.markdown("""
<div class="app-header">
    <div style="display: flex; align-items: center; gap: 16px;">
        <div style="background: rgba(255, 255, 255, 0.2); border-radius: 12px; width: 60px; height: 60px; display: flex; align-items: center; justify-content: center;">
            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M12 22C17.5228 22 22 17.5228 22 12C22 6.47715 17.5228 2 12 2C6.47715 2 2 6.47715 2 12C2 17.5228 6.47715 22 12 22Z" stroke="white" stroke-width="2"/>
                <path d="M16 12L12 8M12 8L8 12M12 8V16" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
        </div>
        <div>
            <div class="app-title">Smart Credit Risk & Investment Analyzer</div>
            <div class="app-subtitle">AI-Powered Financial Risk Assessment & Investment Recommendations</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)


col1, col2 = st.columns([1, 2])

with col1:
    with st.form("financial_inputs"):
        st.markdown("""
        <div class="section-header">
            <svg class="section-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M12 12C14.21 12 16 10.21 16 8C16 5.79 14.21 4 12 4C9.79 4 8 5.79 8 8C8 10.21 9.79 12 12 12Z" stroke="currentColor" stroke-width="2"/>
                <path d="M20 20C20 16.13 16.41 13 12 13C7.59 13 4 16.13 4 20" stroke="currentColor" stroke-width="2"/>
            </svg>
            Client Profile
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="section-header">
            <svg class="section-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M12 2L2 7L12 12L22 7L12 2Z" stroke="currentColor" stroke-width="2"/>
                <path d="M2 17L12 22L22 17" stroke="currentColor" stroke-width="2"/>
                <path d="M2 12L12 17L22 12" stroke="currentColor" stroke-width="2"/>
            </svg>
            Financial Information
        </div>
        """, unsafe_allow_html=True)

        income = st.number_input(" Monthly Income", min_value=0, step=1000, value=0)
        savings = st.number_input(" Total Savings", min_value=0, step=1000, value=0)
        debt = st.number_input(" Outstanding Debt", min_value=0, step=1000, value=0)
        debt_type = st.selectbox(" Debt Type", ["Credit Card Debt", "Unsecured Debt", "Car Loan", "Consumer Loan", "Student Loan", "Home Loan", "None"], index=None)

        st.markdown("""
        <div class="section-header">
            <svg class="section-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M21 4H3C1.89543 4 1 4.89543 1 6V18C1 19.1046 1.89543 20 3 20H21C22.1046 20 23 19.1046 23 18V6C23 4.89543 22.1046 4 21 4Z" stroke="currentColor" stroke-width="2"/>
                <path d="M12 12C13.6569 12 15 10.6569 15 9C15 7.34315 13.6569 6 12 6C10.3431 6 9 7.34315 9 9C9 10.6569 10.3431 12 12 12Z" stroke="currentColor" stroke-width="2"/>
            </svg>
            Loan Information
        </div>
        """, unsafe_allow_html=True)

        type_loan = st.selectbox(" Loan Type", ["Credit Card Loan", "Personal Loan", "Home Loan", "Car Loan", "Business Loan", "Education Loan", "Medical Loan"], index=None)
        loan_amount = st.number_input(" Requested Loan Amount", min_value=0, step=1000, value=10)
        collateral = st.number_input(" Collateral Value", min_value=0, step=1000, value=0)

        st.markdown("""
        <div class="section-header">
            <svg class="section-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M3 3V21H21" stroke="currentColor" stroke-width="2"/>
                <path d="M19 5L12 12L9 9L3 15" stroke="currentColor" stroke-width="2"/>
            </svg>
            Investment Information
        </div>
        """, unsafe_allow_html=True)

        inv_amount = st.number_input(" Investment Amount", min_value=0, step=1000, value=0)
        inv_type = st.selectbox(" Investment Type", ["Stocks", "Bonds", "Real Estate", "Funds"], index=None)
        inv_time = st.number_input("Time Period (years)", min_value=1, step=1, value=1)
        
        submit_button = st.form_submit_button(label=" Analyze Profile", use_container_width=True)
        if submit_button:
            st.success(" Profile analyzed successfully!")

        # Calculate credit score and 
        input_data = np.array([[income, savings, debt]])
        input_scaled = scaler.transform(input_data)
        predictions = model.predict(input_scaled)
        credit = round(predictions[0])
        
        # Adjust credit score based on debt type
        if debt_type == "Credit Card Debt":
            credit -= 80
        elif debt_type == "Unsecured Debt":
            credit -= 60
        elif debt_type == "Car Loan":
            credit -= 40
        elif debt_type == "Consumer Loan":
            credit -= 30
        elif debt_type == "Student Loan":
            credit -= 15
        elif debt_type == "Home Loan":
            credit -= 10
        elif debt_type == "None":
            credit += 30

        ratio = round(debt / income * 100, 2) if income != 0 else 0
        loan_data = [[income, ratio, credit]]

        # Credit Score Classification
        X2 = [[300],[310],[320],[330],[340],[350],[360],[370],[380],[390],[400],
        [410],[420],[430],[440],[450],[460],[470],[480],[490],[500],
        [510],[520],[530],[540],[550],[560],[570],[580],[590],[600],
        [610],[620],[630],[640],[650],[660],[670],[680],[690],[700],
        [710],[720],[730],[740],[750],
        [760],[770],[780],[790],[800]]

        y2 = ['Very Poor', 'Very Poor', 'Very Poor', 'Very Poor', 'Very Poor', 'Very Poor', 'Very Poor', 'Very Poor', 'Very Poor', 'Very Poor', 'Very Poor',
              'Poor', 'Poor', 'Poor', 'Poor', 'Poor', 'Poor', 'Poor', 'Poor', 'Poor', 'Poor',
              'Average', 'Average', 'Average', 'Average', 'Average', 'Average', 'Average', 'Average', 'Average', 'Average',
              'Good', 'Good', 'Good', 'Good', 'Good', 'Good', 'Good','Good', 'Good', 'Good',
              'Very Good', 'Very Good', 'Very Good', 'Very Good', 'Very Good',
              'Excellent', 'Excellent', 'Excellent', 'Excellent', 'Excellent'] 

        knn = KNeighborsClassifier(n_neighbors=6).fit(X2, y2)

        # Loan Default Prediction
        X1 = df[["INCOME","R_DEBT_INCOME","CREDIT_SCORE"]].values
        Y1 = df["DEFAULT"].values
        model1 = LogisticRegression()
        model1.fit(X1, Y1)
        default = round(model1.predict_proba(loan_data)[0][1]*100)

        # Bank Risk Assessment
        amount_lost = loan_amount - collateral
        expected_loss = (amount_lost / loan_amount) * 100 if loan_amount > 0 else 0

        X3 = [[i*0.5] for i in range(51)]
        y3 = (["Low Risk"] * 10 + ["Moderate Risk"] * 16 + ["High Risk"] * 13 + ["Extreme Risk"] * 12)

        knn_risk = KNeighborsClassifier(n_neighbors=4).fit(X3, y3)
        risk = knn_risk.predict([[expected_loss]])[0]

        # Client Segmentation
        net_worth = (income + savings + collateral + inv_amount) - debt

        X4 = [[0],[5000],[10000],[25000],[50000],
            [60000],[75000],[85000],[100000],
            [150000],[200000],[250000],[300000],[350000],[400000],[450000],[500000],
            [600000],[700000],[800000]]
        
        y4 = ["Low Net Worth Individual"] * 5 + ["Moderate Net Worth Individual"] * 4 + ["High Net Worth Individual"] * 8 + ["Ultra High Net Worth Individual"] * 3

        knn_segment = KNeighborsClassifier(n_neighbors=4).fit(X4, y4)
        client_class = knn_segment.predict([[net_worth]])

# Results Display
with col2:
    if submit_button:
        with st.container():
            st.markdown("""
            <div class="financial-summary">
                <div class="section-header" style="color: white; border-color: rgba(255,255,255,0.2);">
                    <svg class="section-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <path d="M4 4H20C21.1 4 22 4.9 22 6V18C22 19.1 21.1 20 20 20H4C2.9 20 2 19.1 2 18V6C2 4.9 2.9 4 4 4Z" stroke="white" stroke-width="2"/>
                        <path d="M12 8V16M8 12H16" stroke="white" stroke-width="2"/>
                    </svg>
                    Financial Summary
                </div>
            """, unsafe_allow_html=True)

            col3, col4, col5, col6 = st.columns([1, 0.5, 1, 0.5])

            with col3:
                st.markdown(f"""
                <div class="financial-item">
                    <span> Income:</span>
                    <span class="financial-value">${income:,.0f}</span>
                </div>
                <div class="financial-item">
                    <span> Savings:</span>
                    <span class="financial-value">${savings:,.0f}</span>
                </div>
                <div class="financial-item">
                    <span> Debt:</span>
                    <span class="financial-value">${debt:,.0f}</span>
                </div>
                <div class="financial-item">
                    <span> Collateral:</span>
                    <span class="financial-value">${collateral:,.0f}</span>
                </div>
                """, unsafe_allow_html=True)

            with col5:
                st.markdown(f"""
                <div class="financial-item">
                    <span> Investment:</span>
                    <span class="financial-value">${inv_amount:,.0f}</span>
                </div>
                <div class="financial-item">
                    <span> Type:</span>
                    <span class="financial-value">{inv_type or 'Not Selected'}</span>
                </div>
                <div class="financial-item">
                    <span>Time Period:</span>
                    <span class="financial-value">{inv_time} years</span>
                </div>
                <div class="financial-item">
                    <span> Net Worth:</span>
                    <span class="financial-value" style="color: #90EE90; font-size: 18px;">${net_worth:,.0f}</span>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

        # Risk Assessment
        with st.container():
            st.markdown(f"""
            <div class="risk-container">
                <div class="section-header" style="color: white; border-color: rgba(255,255,255,0.2);">
                    <svg class="section-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <path d="M12 9V11M12 15H12.01M5.07 19H18.93A2.07 2.07 0 0021 16.93V7.07A2.07 2.07 0 0018.93 5H5.07A2.07 2.07 0 003 7.07V16.93A2.07 2.07 0 005.07 19Z" stroke="white" stroke-width="2"/>
                    </svg>
                    Risk Assessment
                </div>
                <div style="display: flex; gap: 1rem;">
                    <div class="risk-card" style="flex: 1;">
                        <div class="risk-score">{credit}</div>
                        <div class="risk-label">Credit Score</div>
                    </div>
                    <div class="risk-card" style="flex: 1;">
                        <div class="risk-score" style="color: {'#ffcccb' if default > 15 else '#98fb98'}">{default}%</div>
                        <div class="risk-label">Loan Default</div>
                    </div>
                </div>
                <div class="recommendation-card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span> Risk Level:</span>
                        <span class="status-badge {'high' if risk in ['High Risk', 'Extreme Risk'] else 'moderate' if risk == 'Moderate Risk' else 'low'}">
                            {risk}
                        </span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Client Segmentation
        with st.container():
            st.markdown(f"""
            <div class="segmentation-container">
                <div class="section-header" style="color: white; border-color: rgba(255,255,255,0.2);">
                    <svg class="section-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2" stroke="white" stroke-width="2"/>
                        <path d="M9 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8z" stroke="white" stroke-width="2"/>
                        <path d="M23 21v-2a4 4 0 0 0-3-3.87" stroke="white" stroke-width="2"/>
                        <path d="M16 3.13a4 4 0 0 1 0 7.75" stroke="white" stroke-width="2"/>
                    </svg>
                    Client Segmentation
                </div>
                <div class="segmentation-card">
                    <div style="font-size: 1.4rem; font-weight: 700; margin-bottom: 8px;">
                        🏆 {client_class[0]}
                    </div>
                    <div style="opacity: 0.9;">Based on comprehensive net worth analysis</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
           
        # Investment Recommendation
        with st.container():
            recommendation = {
                "Low Net Worth Individual": {
                    "type": "Fixed Deposits & Government Bonds",
                    "returns": "5% - 7%",
                    "risk": "Low Risk"
                },
                "Moderate Net Worth Individual": {
                    "type": "Equity Mutual Funds & Real Estate",
                    "returns": "12% - 16%",
                    "risk": "Moderate Risk"
                },
                "High Net Worth Individual": {
                    "type": "Venture Capital & Private Equity",
                    "returns": "20% - 30%",
                    "risk": "High Risk"
                },
                "Ultra High Net Worth Individual": {
                    "type": "Alternative Investments & Hedge Funds",
                    "returns": "25% - 35%",
                    "risk": "High Risk"
                }
            }.get(client_class[0], {
                "type": "Conservative Investments",
                "returns": "3% - 5%",
                "risk": "Low Risk"
            })

            st.markdown(f"""
            <div class="investment-container">
                <div class="section-header" style="color: white; border-color: rgba(255,255,255,0.2);">
                    <svg class="section-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" stroke="white" stroke-width="2"/>
                        <path d="m17 8-5-5-5 5" stroke="white" stroke-width="2"/>
                        <path d="M12 3v12" stroke="white" stroke-width="2"/>
                    </svg>
                    Investment Recommendations
                </div>
                <div class="recommendation-card">
                    <div style="margin-bottom: 1rem;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                            <span> Type of Investment Recommodation:</span>
                            <span class="status-badge {'high' if recommendation['risk'] == 'High Risk' else 'moderate' if recommendation['risk'] == 'Moderate Risk' else 'low'}">
                                {recommendation['risk']}
                            </span>
                        </div>
                        <div style="border-top: 1px solid rgba(255,255,255,0.2); padding-top: 12px;">
                            <div style="margin-bottom: 12px;">
                                <span style="opacity: 0.9;"> Recommended Investments:</span>
                                <div style="font-weight: 700; font-size: 16px; margin-top: 4px;">
                                    {recommendation['type']}
                                </div>
                            </div>
                            <div>
                                <span style="opacity: 0.9;"> Expected Returns:</span>
                                <div style="color: #90EE90; font-weight: 700; font-size: 18px; margin-top: 4px;">
                                    {recommendation['returns']}
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Loan Approval Status
        with st.container():
            status_mapping = {
                "Low Risk": {"status": "✅ Approved", "color": "#10b981", "bg": "#10b981"},
                "Moderate Risk": {"status": "⚠️ Approved with Conditions", "color": "#f59e0b", "bg": "#f59e0b"},
                "High Risk": {"status": "🔍 Under Review", "color": "#ef4444", "bg": "#ef4444"},
                "Extreme Risk": {"status": "❌ Rejected", "color": "#dc2626", "bg": "#dc2626"}
            }
            
            approval_info = status_mapping.get(risk, status_mapping["Extreme Risk"])
            
            st.markdown(f"""
            <div class="approval-container">
                <div class="section-header" style="color: white; border-color: rgba(255,255,255,0.2);">
                    <svg class="section-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <path d="M9 12l2 2 4-4" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
                        <path d="M21 12c-1.1 0-2.1-.4-2.8-1.2L12 4.6 5.8 10.8c-.7.8-1.7 1.2-2.8 1.2" stroke="white" stroke-width="2"/>
                    </svg>
                    Loan Approval Status
                </div>
                <div class="approval-card">
                    <div style="font-size: 1.5rem; font-weight: 700; margin-bottom: 8px;">
                        {approval_info['status']}
                    </div>
                    <div style="opacity: 0.9; font-size: 14px;">
                        Based on comprehensive risk assessment
                    </div>
                    <div style="margin-top: 1rem; padding-top: 1rem; border-top: 1px solid rgba(255,255,255,0.2);">
                        <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                            <span style="opacity: 0.9;">Loan Amount:</span>
                            <span style="font-weight: 700;">${loan_amount:,.0f}</span>
                        </div>
                        <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                            <span style="opacity: 0.9;">Collateral:</span>
                            <span style="font-weight: 700;">${collateral:,.0f}</span>
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)