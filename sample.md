# PROJECT: Production-Grade CIFAR-10 Image Classification Web Application Using Flask

## 1. ROLE AND EXPECTATIONS

Act as a Senior Python Developer, Machine Learning Engineer, Flask Backend Architect, and Senior UI/UX Designer.

Build a complete, production-quality Image Classification Web Application using:

- Python
- Flask
- TensorFlow / Keras
- HTML5
- CSS3
- JavaScript
- Bootstrap 5 (only if needed)
- Responsive UI design

I have uploaded an existing Jupyter Notebook:

`CIFAR10_small_images_predict.ipynb`

IMPORTANT:
Use my uploaded notebook as the source of truth for the machine learning model.

Do not replace my existing ANN model with CNN, MobileNet, ResNet, or any other architecture.

First inspect the notebook, understand its architecture, preprocessing, training configuration, and saved model format.

The objective is to create a complete application that allows users to upload an image, predict its CIFAR-10 category, view prediction confidence, and clear the previous prediction to upload another image.

---

## 2. EXISTING MACHINE LEARNING MODEL

My existing model uses the CIFAR-10 dataset.

Dataset details:

- Training samples: 50,000
- Testing samples: 10,000
- Image dimensions: 32 × 32 × 3
- Image format: RGB
- Number of classes: 10

Existing ANN architecture:

1. Flatten()
2. Dense(200, activation='relu')
3. Dense(100, activation='relu')
4. Dense(10, activation='softmax')

Model compilation:

- Optimizer: Adam
- Loss: sparse_categorical_crossentropy
- Metrics: accuracy

Training configuration:

- Batch size: 50
- Epochs: 10
- Validation split: 0.2

Preprocessing:

`x_train = x_train / 255.0`

`x_test = x_test / 255.0`

Saved model:

`img_intel.h5`

CIFAR-10 class labels:

0. Airplane
1. Automobile
2. Bird
3. Cat
4. Deer
5. Dog
6. Frog
7. Horse
8. Ship
9. Truck

IMPORTANT MODEL REQUIREMENTS:

- Preserve the existing ANN architecture.
- Do not silently modify model layers.
- Do not retrain the model every time Flask starts.
- Load the saved model once when the Flask application initializes.
- If the model file is missing, provide a clear error message and instructions to generate it from the uploaded notebook.
- If necessary, create a separate training/export script that follows the notebook architecture.
- Verify model input and output shapes before implementing prediction.

---

## 3. APPLICATION FUNCTIONALITY

Build the following functionality.

### Feature 1: Image Upload

Create a premium image upload component.

Requirements:

- Support JPG, JPEG, and PNG images.
- Support drag-and-drop upload.
- Support clicking the upload area to select an image.
- Display the selected image preview.
- Display the image filename.
- Display image dimensions when available.
- Show an upload progress or loading indicator during prediction.
- Validate file size and file type.
- Show user-friendly validation errors.

The uploaded image must be converted into RGB format.

Resize it to:

32 × 32 pixels

Normalize pixel values:

Pixel values / 255.0

Reshape the image to match the model's expected input dimensions.

IMPORTANT:
Use exactly the same preprocessing as the original notebook.

### Feature 2: Image Prediction

When the user clicks the Predict Image button:

1. Validate the uploaded file.
2. Read the image securely.
3. Convert the image to RGB.
4. Resize to 32 × 32.
5. Convert to a NumPy array.
6. Normalize pixel values between 0 and 1.
7. Add the batch dimension.
8. Pass the processed image to the loaded ANN model.
9. Get the prediction probabilities.
10. Identify the class with the highest probability.
11. Return the predicted class and confidence percentage.

Display:

- Predicted class name.
- Confidence percentage.
- Uploaded image.
- Prediction status.

Also display the top 3 predicted classes with their respective confidence percentages.

Use attractive progress bars to represent confidence scores.

Important:
Clearly label confidence as model prediction confidence, not guaranteed classification accuracy.

### Feature 3: Clear / Reset Previous Prediction

This feature is mandatory.

Create a clearly visible Clear Image or Reset button.

When the user clicks Clear:

- Remove the previous uploaded image.
- Remove the image preview.
- Remove the previous prediction result.
- Remove confidence percentages.
- Remove top 3 prediction results.
- Reset the filename.
- Clear any error messages.
- Reset the upload component.
- Return the application to its initial state.

The user must be able to upload a completely new image after clearing.

The Clear button must work without refreshing the entire browser page.

Use JavaScript for client-side state reset.

Also provide a backend cleanup mechanism for temporary uploaded files if temporary storage is used.

Do not delete files outside the application's dedicated temporary upload directory.

### Feature 4: Prediction Result UI

After successful prediction, display a premium prediction result card.

Example:

Predicted Object: Cat

Confidence: 87.45%

Top Predictions:

Cat - 87.45%
Dog - 8.20%
Frog - 2.15%

The values above are illustrative only. Always display actual model output.

Use a clean visualization with:

- Prediction result card.
- Confidence percentage.
- Top 3 prediction list.
- Horizontal confidence bars.
- Uploaded image preview.

### Feature 5: Error Handling

Handle the following scenarios:

- No image selected.
- Unsupported file extension.
- Invalid image content.
- Image file too large.
- Corrupted image.
- Model file missing.
- Model loading failure.
- Prediction failure.
- Server error.
- Empty upload request.

Display understandable error messages.

Do not expose Python stack traces or sensitive server information to the user.

---

## 4. PREMIUM UI/UX DESIGN REQUIREMENTS

Create a modern, premium, professional AI image-classification dashboard.

Design inspiration:

- Modern AI SaaS dashboards.
- Premium analytics applications.
- Clean enterprise web applications.
- Minimalist modern interfaces.

### Color Palette

Use a premium dark navy and electric violet color combination.

Primary background:
#0B1020

Secondary background:
#121A2B

Card background:
#182338

Primary accent:
#8B5CF6

Secondary accent:
#38BDF8

Success:
#22C55E

Main text:
#F8FAFC

Secondary text:
#94A3B8

Borders:
#293449

Use gradients carefully.

Avoid excessive gradients, excessive shadows, and unnecessary animations.

### Application Layout

Create the following layout:

A. Navigation Bar

- Application logo/icon.
- Application name: VisionAI.
- Home navigation.
- About Model navigation.
- Responsive mobile navigation.

B. Hero Section

Title:

"See Beyond Pixels"

Subtitle:

"Upload an image and let artificial intelligence identify what it sees."

Display a small badge:

"Powered by ANN + CIFAR-10"

C. Upload Section

Create a large, attractive drag-and-drop upload area.

Display:

- Upload icon.
- "Drag and drop your image here"
- "or browse files"
- Supported formats: JPG, JPEG, PNG.
- Maximum upload size indicator.

D. Image Preview Section

After selecting an image:

- Show image preview.
- Display image filename.
- Show image dimensions.
- Display Predict button.
- Display Clear button.

E. Prediction Result Section

Only display this section after successful prediction.

Show:

- Predicted class.
- Confidence percentage.
- Top 3 predictions.
- Confidence progress bars.
- Uploaded image preview.

F. About Model Section

Display:

Model Name: CIFAR-10 ANN Classifier

Architecture:
Flatten → Dense(200) → Dense(100) → Dense(10)

Dataset:
CIFAR-10

Input Size:
32 × 32 RGB

Classes:
10

Framework:
TensorFlow / Keras

G. Footer

Display:

"Built with Python, Flask, TensorFlow and Keras."

### UI/UX Behavior

- Fully responsive design.
- Desktop, tablet, and mobile support.
- Smooth but subtle transitions.
- Clear hover states.
- Loading animation during prediction.
- Disable Predict button while processing.
- Prevent duplicate prediction submissions.
- Display toast notifications for successful and failed operations.
- Ensure accessible labels and keyboard navigation.
- Use consistent spacing, typography, and border radius.

The initial application should look professional even before uploading an image.

---

## 5. PRODUCTION-GRADE PROJECT STRUCTURE

Follow a clean, modular, maintainable Flask architecture.

Do not place all application logic inside app.py.

Use this structure:

cifar10-image-classifier/
│
├── app/
│   ├── __init__.py
│   ├── config.py
│   │
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── main_routes.py
│   │   └── prediction_routes.py
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   ├── model_service.py
│   │   ├── prediction_service.py
│   │   └── image_service.py
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── validators.py
│   │   ├── image_preprocessing.py
│   │   └── logger.py
│   │
│   ├── templates/
│   │   ├── base.html
│   │   ├── index.html
│   │   └── components/
│   │       ├── navbar.html
│   │       ├── upload.html
│   │       ├── preview.html
│   │       └── prediction_result.html
│   │
│   └── static/
│       ├── css/
│       │   ├── style.css
│       │   └── responsive.css
│       │
│       ├── js/
│       │   ├── app.js
│       │   ├── upload.js
│       │   └── prediction.js
│       │
│       └── images/
│
├── models/
│   └── img_intel.h5
│
├── notebooks/
│   └── CIFAR10_small_images_predict.ipynb
│
├── scripts/
│   └── verify_model.py
│
├── tests/
│   ├── __init__.py
│   ├── test_routes.py
│   ├── test_prediction.py
│   └── test_image_validation.py
│
├── logs/
│
├── instance/
│
├── .env.example
├── .gitignore
├── requirements.txt
├── run.py
├── wsgi.py
├── Dockerfile
├── docker-compose.yml
└── README.md

Follow separation of concerns.

Responsibilities:

- Routes: Handle HTTP requests and responses.
- Services: Handle prediction and model operations.
- Utils: Handle image processing, validation, and logging.
- Templates: Handle HTML structure.
- Static: Handle CSS and JavaScript.
- Models: Store trained model artifacts.
- Tests: Validate application functionality.

Use Flask application factory pattern.

Use environment-based configuration.

Use logging instead of print statements.

---

## 6. FLASK BACKEND REQUIREMENTS

Create the following endpoints:

### GET /

Render the main application page.

### POST /predict

Accept an uploaded image.

Return JSON:

{
  "success": true,
  "predicted_class": "Cat",
  "confidence": 87.45,
  "top_predictions": [
    {
      "class_name": "Cat",
      "confidence": 87.45
    },
    {
      "class_name": "Dog",
      "confidence": 8.20
    },
    {
      "class_name": "Frog",
      "confidence": 2.15
    }
  ]
}

These are example response values only.

Return actual model predictions.

### POST /clear

Provide a backend cleanup endpoint if server-side temporary upload storage is implemented.

The frontend should reset immediately without requiring a complete page reload.

### GET /health

Return application health status.

Include model readiness information without exposing sensitive information.

Use appropriate HTTP status codes.

---

## 7. SECURITY AND PRODUCTION REQUIREMENTS

Implement:

- File extension validation.
- Actual image-content validation.
- Maximum upload size configuration.
- Secure filename handling.
- Safe image decoding.
- Controlled temporary file storage.
- Environment variable configuration.
- Secret key management.
- Error handling.
- Logging.
- Input validation.
- No hardcoded production secrets.
- No unnecessary file retention.
- No direct execution of uploaded files.

Do not trust the filename or MIME type alone.

Avoid storing uploaded images permanently unless explicitly required.

Use a dedicated temporary directory with appropriate cleanup.

---

## 8. MODEL SERVICE IMPLEMENTATION

Implement a dedicated model service.

Responsibilities:

1. Load the Keras model once during application initialization.
2. Maintain a reusable model instance.
3. Validate the model's input shape.
4. Validate the model's output shape.
5. Expose a prediction method.
6. Handle model loading and prediction exceptions.
7. Avoid reloading the model for every request.

Use compatible TensorFlow/Keras dependencies based on the existing .h5 model.

Do not use unsafe or unnecessary custom object loading.

Verify compatibility before choosing package versions.

---

## 9. TESTING REQUIREMENTS

Create automated tests using pytest.

Test the following:

1. Homepage loads successfully.
2. Valid JPG image upload.
3. Valid PNG image upload.
4. Invalid file extension.
5. Invalid image content.
6. Missing image.
7. Oversized image.
8. Prediction response format.
9. Top 3 predictions.
10. Model unavailable scenario.
11. Clear/reset functionality.
12. Health endpoint.

Use mocked model predictions where appropriate so tests do not require expensive model inference.

Also perform a real integration test using the actual trained model.

Verify that the prediction output contains exactly 10 class probabilities and that the probabilities are valid.

---

## 10. DEPLOYMENT REQUIREMENTS

Prepare the application for production deployment.

Include:

- requirements.txt
- Dockerfile
- docker-compose.yml
- wsgi.py
- .env.example
- README.md

Use Gunicorn as the production WSGI server.

Do not use Flask's development server in production.

Include deployment instructions for:

1. Local development.
2. Virtual environment setup.
3. Dependency installation.
4. Model placement.
5. Application startup.
6. Running automated tests.
7. Docker deployment.
8. Production deployment using Gunicorn.

Document environment variables and configuration.

---

## 11. IMPLEMENTATION WORKFLOW

Follow these phases in order.

PHASE 1: NOTEBOOK ANALYSIS

- Inspect my uploaded notebook.
- Understand the model architecture.
- Identify preprocessing.
- Identify the saved model path.
- Verify the output classes.
- Check whether the actual .h5 model file exists.
- If missing, explain how to generate it.

PHASE 2: PROJECT SETUP

- Create the production-grade folder structure.
- Create Flask application factory.
- Configure application settings.
- Create requirements.txt.

PHASE 3: MACHINE LEARNING INTEGRATION

- Implement model_service.py.
- Implement image_preprocessing.py.
- Implement prediction_service.py.
- Verify the actual model prediction.

PHASE 4: BACKEND DEVELOPMENT

- Implement Flask routes.
- Implement image validation.
- Implement prediction API.
- Implement error handling.
- Implement health endpoint.

PHASE 5: FRONTEND DEVELOPMENT

- Build the premium VisionAI interface.
- Implement drag-and-drop upload.
- Implement image preview.
- Implement Predict functionality.
- Implement prediction results.
- Implement Clear/Reset functionality.
- Make the UI responsive.

PHASE 6: TESTING

- Run all automated tests.
- Test actual image uploads.
- Verify predictions.
- Verify clear/reset functionality.
- Fix all errors.

PHASE 7: DEPLOYMENT

- Create Docker configuration.
- Configure Gunicorn.
- Prepare README.md.
- Verify the production startup command.

---

## 12. FINAL ACCEPTANCE CRITERIA

The application is considered complete only when:

1. The original ANN model is integrated successfully.
2. Users can upload JPG, JPEG, and PNG images.
3. Uploaded images are correctly converted to RGB.
4. Images are resized to 32 × 32.
5. Normalization matches the original notebook.
6. Prediction results are displayed correctly.
7. Top 3 predictions are displayed.
8. Confidence percentages are displayed.
9. Clear button completely resets the UI.
10. Users can upload another image after clearing.
11. UI works on desktop and mobile.
12. Backend validation and error handling work.
13. Automated tests pass.
14. Production folder structure is followed.
15. Gunicorn deployment configuration works.
16. README contains complete setup instructions.

---

## 13. IMPORTANT INSTRUCTIONS FOR ANTIGRAVITY

Work directly with the uploaded notebook and the current project workspace.

Do not generate only sample code or pseudocode.

Create actual files with complete, working implementations.

Before creating files, inspect the existing workspace to avoid overwriting important files.

Do not change the original notebook or model architecture.

Do not assume the model file exists simply because the notebook references it.

If something is missing, identify the issue and implement the appropriate solution.

After implementation:

- Show the complete folder structure.
- Explain the responsibilities of important files.
- List all dependencies.
- Provide the commands to run the application.
- Provide the commands to execute tests.
- Explain how to deploy the application.
- Report any known limitations.

Build this as a polished, maintainable, production-ready Flask application, not a basic student demonstration.

Start with PHASE 1 and proceed through all phases.