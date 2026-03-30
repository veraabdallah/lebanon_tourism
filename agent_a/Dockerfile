#defines the base image, slim is a stripped down version->faster download
FROM python:3.11-slim

#setting work directory in the container to /app
WORKDIR /app

#copy from the requirements file to the current dir
COPY requirements.txt .

#no cache dir= dont save downloaded package to folder, to reduce img size
#-r=read
RUN pip install --no-cache-dir -r requirements.txt

#copies agent a into /app
COPY . .

#container listens onport 8000
EXPOSE 8000

#0.0.0.0 tells uvicorn to listen on all network interfaces
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]