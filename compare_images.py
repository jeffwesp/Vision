# from flask import Flask, request, jsonify
# import torch
# from transformers import CLIPProcessor, CLIPModel
# from PIL import Image
# import firebase_admin
# from firebase_admin import credentials, storage
# from io import BytesIO
# import requests
# from datetime import timedelta

# # Initialize Flask app
# app = Flask(__name__)

# # Load the model and processor
# model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
# processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# # Initialize Firebase Admin SDK
# cred = credentials.Certificate(r'.\serviceAccountKey.json')


# firebase_admin.initialize_app(cred, {
#     'storageBucket': 'renewa-app.appspot.com'
# })

# def get_image_embedding(image):
#     inputs = processor(images=image, return_tensors="pt")
#     with torch.no_grad():
#         outputs = model.get_image_features(**inputs)
#     return outputs

# def cosine_similarity(embedding1, embedding2):
#     return torch.nn.functional.cosine_similarity(embedding1, embedding2)

# def load_image_from_url(url):
#     response = requests.get(url)
#     image = Image.open(BytesIO(response.content)).convert("RGB")
#     return image

# @app.route('/compare', methods=['POST'])
# def compare_images():
#     # Retrieve URLs from the request
#     image_url = request.form['image_url']
#     folder_url = request.form['folder_url']

#     # Load and preprocess the target image
#     image1 = load_image_from_url(image_url)
#     image1_embedding = get_image_embedding(image1)

#     # Access Firebase Storage
#     bucket = storage.bucket()
#     blobs = bucket.list_blobs(prefix=folder_url)

#     similarities = []
#     for blob in blobs:
#         if blob.name.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
#             image2_url = blob.generate_signed_url(timedelta(minutes=15))  # Generate a signed URL
#             image2 = load_image_from_url(image2_url)
#             image2_embedding = get_image_embedding(image2)
#             similarity = cosine_similarity(image1_embedding, image2_embedding).item()
#             similarities.append((blob.name, similarity))

#     # Check for similarities greater than or equal to 90%
#     duplicate_images = [filename for filename, sim in similarities if sim >= 0.90 or sim < 0.50]

#     if duplicate_images:
#         return jsonify({"status": "duplicate", "duplicates": duplicate_images})
#     else:
#         return jsonify({"status": "unique"})

# if __name__ == '__main__':
#     app.run(debug=True)
import os
from flask import Flask, request, jsonify
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import requests
from io import BytesIO
import firebase_admin
from firebase_admin import credentials, storage
import logging
import datetime
from google.cloud import storage as gcs_storage
from urllib.parse import urlparse

# Initialize Firebase Admin SDK
cred = credentials.Certificate('./serviceAccountKey.json')
firebase_admin.initialize_app(cred, {
    'storageBucket': 'renewa-app.appspot.com'
})

app = Flask(__name__)

# Set up logging
logging.basicConfig(level=logging.DEBUG)

# Load the model and processor
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def get_image_embedding(image):
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model.get_image_features(**inputs)
    return outputs

def cosine_similarity(embedding1, embedding2):
    return torch.nn.functional.cosine_similarity(embedding1, embedding2)

def load_image_from_url(url):
    logging.debug(f"Loading image from URL: {url}")
    response = requests.get(url)
    if response.status_code != 200:
        logging.error(f"Failed to fetch image from URL: {url}, Status code: {response.status_code}")
        return None
    
    content_type = response.headers.get('Content-Type')
    logging.debug(f"Content type: {content_type}")
    
    if 'image' not in content_type:
        logging.error(f"URL does not point to an image: {url}")
        return None

    try:
        image = Image.open(BytesIO(response.content)).convert("RGB")
        return image
    except Exception as e:
        logging.error(f"Error loading image from URL: {url}, Error: {str(e)}")
        return None

def generate_signed_url(blob_name, expiration_time=3600):
    bucket = storage.bucket()
    blob = bucket.blob(blob_name)
    url = blob.generate_signed_url(expiration=datetime.timedelta(seconds=expiration_time))
    return url

@app.route('/compare', methods=['POST'])
def compare_images():
    image_url = request.form['image_url']
    folder_url = request.form['folder_url']
    
    logging.debug(f"Received image_url: {image_url}")
    logging.debug(f"Received folder_url: {folder_url}")
    
    # Load the image to compare
    main_image = load_image_from_url(image_url)
    if main_image is None:
        return jsonify({'status': 'error', 'message': 'Failed to load main image'}), 400

    main_embedding = get_image_embedding(main_image)
    
    # Connect to Firebase storage
    bucket = storage.bucket()
    
    # Extract the prefix from the folder_url
    if folder_url.startswith("gs://"):
        folder_prefix = folder_url.split("gs://renewa-app.appspot.com/")[1]
    elif folder_url.startswith("https://"):
        folder_prefix = folder_url.split("https://renewa-app.appspot.com/")[1]
    else:
        folder_prefix = folder_url
    
    logging.debug(f"Using folder prefix: {folder_prefix}")
    
    blobs = bucket.list_blobs(prefix=folder_prefix)
    
    duplicates = []
    similarities = []
    
    # Extract file name from image_url
    parsed_url = urlparse(image_url)
    image_file_name = os.path.basename(parsed_url.path)

    for blob in blobs:
        # Skip comparing the image to itself
        if blob.name.split('/')[-1] == image_file_name:
            continue

        # Generate a signed URL for the image
        url = generate_signed_url(blob.name)
        
        folder_image = load_image_from_url(url)
        if folder_image is None:
            continue

        folder_embedding = get_image_embedding(folder_image)
        
        similarity = cosine_similarity(main_embedding, folder_embedding).item()
        similarities.append(similarity)
        
        if similarity < 0.99 and similarity>=0.90:
            duplicates.append(blob.name)
        
    
    logging.debug(f"Similarities: {similarities}")
    
    if len(duplicates): 
        return jsonify({'status': 'duplicate', 'duplicates': duplicates, 'similarity': similarities}), 200
    else:
        return jsonify({'status': 'unique', 'similarity': similarities}), 200

if __name__ == '__main__':
    app.run(debug=True)
