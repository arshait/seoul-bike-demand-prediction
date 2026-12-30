FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

RUN useradd --create-home appuser
COPY bike_demand.py predict.py ./
COPY models/bike_demand.joblib models/bike_demand.joblib
USER appuser

EXPOSE 9696
CMD ["python", "-m", "uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "9696"]
