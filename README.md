SaaS Customer Churn Prediction System
Project Overview
This project provides an end-to-end AI solution for predicting customer churn in a SaaS CRM environment. By analyzing user behavior, support interactions, and payment history, the system identifies at-risk customers, allowing businesses to implement proactive retention strategies.

🛠 Project Structure
The repository follows a production-ready modular structure:

api/: Contains the FastAPI implementation for model deployment.

data/: Stores the synthetic churn dataset.

models/: Contains the serialized best-performing model (.pkl file).

src/: Modular source code for data processing, training, and local prediction.

generate_dataset.py: Script to generate a realistic synthetic dataset of 6,000 records.

Setup & Execution Instructions
1. Environment Setup
Bash
# Clone the repository
git clone <your-repository-url>
cd ai-churn-predictor

# Activate your Conda environment
conda activate <your-env-name>

# Install dependencies
pip install -r requirements.txt
2. Running the Pipeline
Follow this order to execute the project components:

Generate Data: python generate_dataset.py (Creates 6,000 records with missing values and noise).

Train Model: python src/train.py (Preprocesses data, trains two models, and saves the best one).

Start API: uvicorn api.main:app --reload (Exposes the model at http://127.0.0.1:8000).
