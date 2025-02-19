# Use an official lightweight Python image.
FROM python:3.9-slim

# Set the working directory.
WORKDIR /app

# Copy the requirements file and install dependencies.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy the rest of your application code.
COPY . .

# Expose the port that Cloud Run will use (default is 8080).
EXPOSE 8080

# Use Gunicorn to serve the Flask app.
CMD ["gunicorn", "-b", "0.0.0.0:8080", "--timeout", "220", "compare_images:app"]


