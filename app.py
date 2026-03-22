from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from investment_env import InvestmentEnv
from flask_cors import CORS
from groq import Groq
import os

app = Flask(__name__)
CORS(app)

client = Groq(api_key=os.getenv("API_KEY"))  
market_data = pd.read_csv("market_data.csv")
model = PPO.load("ppo_investment_model")

# Metrics
def sharpe_ratio(values):
    returns = np.diff(values) / values[:-1]
    return float(np.mean(returns) / (np.std(returns) + 1e-8))

def max_drawdown(values):
    values = np.array(values)
    peak = np.maximum.accumulate(values)
    drawdown = (values - peak) / peak
    return float(np.min(drawdown))
def generate_explanation(user_data, sharpe, drawdown, allocation):

    prompt = f"""
    You are a financial AI advisor.

        IMPORTANT CONTEXT:
    - Income is MONTHLY and in Indian Rupees (₹)
    - Expenses are MONTHLY and in Indian Rupees (₹)
    - Investment horizon is in MONTHS (not years)

    User profile:
    Income: {user_data['income']}
    Expenses: {user_data['expenses']}
    Savings rate: {user_data['savings_rate']}
    Risk tolerance: {user_data['risk_tolerance']}
    Age: {user_data['age']}
    Investment horizon: {user_data['investment_horizon']}

    Model Results:
    Sharpe Ratio: {sharpe}
    Max Drawdown: {drawdown}
    Allocation: {allocation}
        Instructions:
    - Do NOT assume yearly values
    - Do NOT convert to dollars
    - Always refer to ₹ (Indian Rupees)
    - Treat horizon strictly as months
    - Keep explanation simple and conversational

    Explain clearly:
    - Why this allocation was chosen
    - Risk level
    - Suitability for the user

    Keep it simple and beginner-friendly.
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

@app.route("/run", methods=["POST"])
def run_model():
    print("Request received!")   # ADD THIS
    data = request.json
    print(data)       
    data = request.json

    
    user = np.array([
        data["income"],
        data["expenses"],
        data["savings_rate"],
        data["risk_tolerance"],
        data["age"],
        data["investment_horizon"]
    ])

    # Normalize (same as training!)
    user = (user - user.mean()) / (user.std() + 1e-8)

    user_df = pd.DataFrame([{
    "income": data["income"],
    "expenses": data["expenses"],
    "savings_rate": data["savings_rate"],
    "risk_tolerance": data["risk_tolerance"],
    "age": data["age"],
    "investment_horizon": data["investment_horizon"]
}])

    env = InvestmentEnv(user_df, market_data)

    obs, _ = env.reset()

    balances = []
    allocations = []

    for _ in range(200):
        action, _ = model.predict(obs)

        obs, reward, terminated, truncated, _ = env.step(action)

        balances.append(env.balance)
        allocations.append(action.tolist())

        if terminated or truncated:
            break
    final_alloc = allocations[-1]

    explanation = generate_explanation(
    user_data=data,
    sharpe=sharpe_ratio(balances),
    drawdown=max_drawdown(balances),
    allocation=final_alloc
)    
    return jsonify({
        "portfolio": balances,
        "sharpe": sharpe_ratio(balances),
        "drawdown": max_drawdown(balances),
        "allocations": allocations,
        "explanation": explanation
    })

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    message = data["message"]

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a financial assistant helping users understand investments."},
            {"role": "user", "content": message}
        ]
    )

    return jsonify({
        "reply": response.choices[0].message.content
    })
if __name__ == "__main__":
    app.run(debug=True)