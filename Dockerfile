FROM python:3.14-slim
WORKDIR /app
RUN apt-get update && apt-get install -y libgomp1
COPY requirements.txt docker_prep.py ./
RUN python docker_prep.py
RUN pip install --no-cache-dir -r torch.txt --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r linux.txt
COPY . .