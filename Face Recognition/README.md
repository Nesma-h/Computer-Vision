# Real-Time Face Recognition using FaceNet

A Real-Time Face Recognition System built using **FaceNet** and **MTCNN**. The system detects faces, extracts facial embeddings, and identifies people by comparing their embeddings with a stored face database.

## Project Overview

This project implements a Face Recognition pipeline using a pretrained FaceNet model instead of VGG-Face.

The system can recognize multiple people in real time using a webcam and display their names with bounding boxes.

## Technologies & Libraries

- Python
- PyTorch
- FaceNet (InceptionResnetV1)
- MTCNN
- OpenCV
- NumPy
- Pandas
- Matplotlib
- tqdm

## Model Architecture

The project consists of the following stages:

1. **Face Detection:** MTCNN detects faces and identifies their locations.
2. **Face Extraction:** Detected faces are cropped, aligned, and resized to 160×160 pixels.
3. **Feature Extraction:** FaceNet (InceptionResnetV1), pretrained on CASIA-WebFace, extracts a 512-dimensional embedding for each face.
4. **Face Database Creation:** A mean embedding is calculated for each registered person.
5. **Face Matching:** Cosine Distance is used to compare new face embeddings with stored embeddings.
6. **Real-Time Recognition:** OpenCV captures webcam frames and displays the recognized person's name or "Unknown".

## Project Structure

```text
Face-Recognition-FaceNet/
│
├── Face_Recognition_FaceNet_Real_Time.ipynb
├── README.md
├── requirements.txt
├── .gitignore
│
└── data Recognition/
    ├── Person_1/
    ├── Person_2/
    └── Person_3/
```

The dataset folder is not included in the repository. Users should provide their own face images or videos.

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd Face-Recognition-FaceNet
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Dataset Preparation

Create a folder for each person inside `data Recognition/`.

Example:

```text
data Recognition/
    Nesma/
        face_0.jpg
        face_1.jpg
    Malak/
        face_0.jpg
        face_1.jpg
```

Alternatively, provide video files and configure the video dictionary in the notebook to extract face images automatically.

## Running the Project

1. Open the Jupyter Notebook.
2. Install the required dependencies.
3. Configure the dataset paths.
4. Run the notebook cells in order.
5. Generate the face database.
6. Start the webcam recognition section.

**Note:** The real-time webcam section uses OpenCV's `VideoCapture` and `imshow`, so it is intended to run locally on a computer with an available webcam. Google Colab requires a different webcam capture implementation.

## Recognition Settings

| Parameter | Value |
|---|---|
| Face Detection Model | MTCNN |
| Recognition Model | FaceNet |
| Pretrained Weights | CASIA-WebFace |
| Input Image Size | 160 × 160 |
| Embedding Dimensions | 512 |
| Confidence Threshold | 0.90 |
| Cosine Distance Threshold | 0.40 |

The thresholds can be adjusted based on the dataset and testing results.

## Expected Output

- A bounding box around each detected face.
- The recognized person's name.
- Cosine distance score.
- "Unknown" for faces that do not match the registered identities.

## Notes

- The project uses pretrained weights; it does not train FaceNet from scratch.
- Face images and generated face databases are not included in this repository for privacy reasons.
- Recognition performance depends on image quality, lighting, face angles, and the selected threshold.

## Author

**Nesma Hesham**

Computer Science & Artificial Intelligence Student  
Benha University
