FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY kardia_extract ./kardia_extract
COPY tests ./tests
COPY allowed_senders*.csv ./
RUN python -m kardia_extract selftest
CMD ["python", "-m", "kardia_extract", "poll"]
