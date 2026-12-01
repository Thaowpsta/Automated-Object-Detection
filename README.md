# Automated Object Detection using VGG16 & ANN

An end-to-end computer vision and deep learning project for automated object detection and classification using **VGG16** for feature extraction and an **Artificial Neural Network (ANN)** for classification, complete with an interactive desktop Graphical User Interface (GUI).

---

## 🚀 Key Features

- **Transfer Learning with VGG16**: Leverages pre-trained convolutional base weights from ImageNet (`include_top=False`) with frozen layers to extract robust image features.
- **Artificial Neural Network (ANN) Classifier**: Custom fully-connected neural network architecture (Dense layers with ReLU and Softmax activation) trained on extracted feature vectors.
- **High Performance**: Achieved **~95.5% test accuracy** with comprehensive evaluation metrics (Confusion Matrix, Precision, Recall, F1-Score).
- **Interactive Tkinter GUI**: A user-friendly desktop application allowing users to upload multiple image files (JPG, PNG, JPEG), run real-time inference, and view predicted object categories in a structured grid layout.

---

## 📂 Project Structure

```text
Automated-Object-Detection/
├── AI_ANN_MODEL.ipynb       # Complete Jupyter Notebook (Preprocessing, VGG16, ANN training, GUI)
├── Documentation.pdf        # Detailed project documentation and report
├── Image Data set/          # Dataset directory containing object category folders
└── README.md                # Project documentation
```

---

## 🛠️ Prerequisites & Dependencies

Ensure you have Python installed along with the required libraries:

```bash
pip install tensorflow keras opencv-python scikit-learn numpy matplotlib seaborn pillow
```

---

## ⚙️ Workflow & Architecture

1. **Data Pre-processing**:
   - Images are loaded, resized, and pre-processed (including RGB/BGR color space conversions).
   - Data splitting (`train_test_split`) and label encoding (`LabelEncoder`).
2. **Feature Extraction**:
   - Input images are passed through the pre-trained **VGG16** model (`weights='imagenet'`).
   - Feature maps are flattened into feature vectors for both training and test datasets.
3. **Model Training & Evaluation**:
   - ANN model compiled with `sparse_categorical_crossentropy` and SGD optimizer.
   - Trained over 20 epochs with validation data monitoring.
   - Evaluated using confusion matrices and classification reports (`precision`, `recall`, `f1-score`).
4. **GUI Inference Application**:
   - Built using Python's `tkinter` and `PIL` libraries.
   - Allows users to select local image files and instantly displays classification results.

---

## 🚀 Usage

1. Open `AI_ANN_MODEL.ipynb` in Jupyter Notebook, JupyterLab, or Android Studio / VS Code.
2. Run cells sequentially to load data, train/load the VGG16 + ANN model, and evaluate performance.
3. Execute the final code block to launch the **Object Detector GUI**.
4. Click **Upload Images** to select test images and view real-time detections.

---

## 📊 Results

- **Test Accuracy**: ~95.5%
- Robust performance across multi-class object categories with balanced precision and recall.

---

## 📄 Documentation

For an in-depth explanation of the methodology, architecture diagrams, and experimental results, refer to [Documentation.pdf](file:///Users/thaowpstasaiid/Documents/Automated-Object-Detection/Documentation.pdf).
