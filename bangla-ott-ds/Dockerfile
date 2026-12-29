FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# build artifacts at image build time so the container starts instantly
RUN python scripts/run_pipeline.py --no-bpr
EXPOSE 8501
CMD ["streamlit", "run", "app/Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
