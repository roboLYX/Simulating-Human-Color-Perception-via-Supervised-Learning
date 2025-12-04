# Color Vision Neural Network: Simulating Human Color Perception with Deep Learning

## 📋 Project Overview

This project demonstrates how a simple neural network can simulate human color perception by classifying RGB values into categorical labels (Red, Green, Blue, Yellow, Gray). Through the analogy of high school learning, this work illustrates the core processes of supervised learning and explores the relationship between artificial neural networks and biological color vision.

**Core Objectives:**
- ✅ Implement a simple feedforward neural network for color classification
- ✅ Compare different data generation strategies (Version 1 vs Version 2)
- ✅ Address class imbalance through weighted loss functions
- ✅ Visualize decision boundaries in RGB color space
- ✅ Explore the connection between neural networks and human color perception

**Key Findings:**
- Version 1: Accuracy degraded due to class imbalance (majority class bias)
- Version 2: Balanced data generation achieved ~90% accuracy
- Decision boundaries align with RGB color cube structure
- Neural networks develop categorical color representations similar to human visual cortex

---

## 🎓 Learning Analogy: High School Education → Supervised Learning

### The Learning Process

**High School Learning:**
1. Receive knowledge from teacher (Input X)
2. Use your brain to work out the result (Model processing)
3. Receive feedback on performance (Compare with correct answer Y)
4. Correct mistakes (Update model parameters)
5. Do more exercises (Repeat training loop)

**Supervised Learning:**
1. Input X → Pass to model
2. Model produces output Y′
3. Compare Y′ with correct answer Y
4. Update model parameters via backpropagation
5. Make new predictions (repeat loop)

### Extended Analogy

- **Semi-Supervised Learning ≈ Master's Degree**: Use small labeled guidance + lots of unlabeled data
- **Unsupervised Learning ≈ PhD**: Discover hidden patterns and structure in raw data
- **Reinforcement Learning ≈ Learning from Feedback**: Agent learns through reward/penalty

---

## 📊 Project Structure

```
Perception/
├── code version 1
│   └── Initial implementation (random data) → Class imbalance issue
├── Code Version 2
│   └── Improved implementation (balanced data) → 90% accuracy
├── Term Project.docx
│   └── Comprehensive report with full analysis
└── README.md (this file)
```

---

## 🧠 Background

### What is Deep Learning?

Deep learning (DL) is a branch of machine learning and artificial intelligence that is now regarded as a core technology of the Fourth Industrial Revolution (4IR).

**Hierarchy:**
```
AI → Machine Learning → Deep Learning → Neural Networks
```

### Why Color Vision?

Using color classification provides:
- **Simplicity**: RGB is 3-dimensional, easy to visualize
- **Relevance**: Connects to human perception
- **Practicality**: Real-world application

---

## 🛠️ Technical Implementation

### Data Generation

**Version 1: Random Generation**
- Problem: Class imbalance (gray class ~70%)
- Result: Majority class bias (87-90% accuracy without learning)

**Version 2: Balanced Generation**
- Solution: 300 samples per class
- Result: ~90% true balanced accuracy

### Model Architecture

```
Input Layer (3) → Hidden Layer (16) → Output Layer (5)
    [R, G, B]      [ReLU activation]    [Color classes]
```

**Design Rationale:**
- Input: 3 nodes for RGB dimensions
- Hidden: 16 nodes (captures complex patterns while staying efficient)
- Output: 5 nodes (5 color categories)
- Loss: Weighted CrossEntropyLoss (handles class imbalance)
- Optimizer: Adam

### Training Process

```
For each epoch:
1. Forward pass: X → Model → Predictions
2. Compute loss: Compare predictions with true labels
3. Backpropagation: Calculate gradients
4. Update: Adjust weights to minimize loss
```

**Key Concepts:**
- **Loss Function**: CrossEntropyLoss measures prediction error
- **Backpropagation**: Computes how to update weights
- **Optimization**: Adam adapts learning rate automatically

---

## 📈 Results

### Version 1: Random Data
- Initial accuracy: 87-90% (majority class bias)
- After weighting: ~30% (penalizes gray overprediction)
- Issue: Model learned to spam majority class

### Version 2: Balanced Data
- Final accuracy: ~90% (true balanced accuracy)
- Fair performance across all color categories
- Decision boundaries align with RGB color cube

### Model Predictions
| RGB Value | Predicted Color |
|-----------|-----------------|
| [255, 0, 0] | Red |
| [0, 255, 0] | Green |
| [0, 0, 255] | Blue |
| [255, 255, 0] | Yellow |
| [123, 123, 123] | Gray |

---

## 🧬 Connection to Human Color Perception

### Biological Vision Pathway

```
Light → Eye (cones/rods) → Retina → LGN (thalamus) → V1 (cortex) → Perception
```

### Key Findings from Literature

1. **Liu, Lu, & Seger (2019)**: Colors are represented **categorically** at higher cognitive levels
2. **de Vries et al. (2022)**: CNNs spontaneously develop **categorical color representations**, similar to human brains
3. **Implication**: Neural networks and biological vision may share similar strategies

---

## ⚠️ Limitations

1. **Oversimplified Labeling**: Fixed thresholds don't capture real human perception
2. **Simple Architecture**: Only processes individual pixels, not images
3. **Idealized Data**: Uniform distribution unlike natural lighting conditions
4. **No Spatial Information**: Can't handle color patches or contextual effects

---

## 🚀 How to Run

### Prerequisites
```bash
pip install torch pandas matplotlib
```

### Run Version 1
```python
python "code version 1"
```

### Run Version 2
```python
python "Code Version 2"
```

### Expected Output
- Training accuracy curve (0% → 90%)
- Model predictions for test RGB values
- Decision boundary visualization on R-G plane

---

## 📚 References

1. Sarker, I. H. (2021). Deep Learning: A Comprehensive Overview
2. Liu, Z., Lu, W., & Seger, C. A. (2019). Perceptual and categorical processing in color categorization
3. de Vries, J. P., et al. (2022). Emergent color categorization in neural networks

---

## 💡 Key Takeaways

1. **Data Quality**: Balanced data is crucial for fair training
2. **Class Imbalance**: A major challenge in real-world ML
3. **Neural Networks Learn Structure**: Similar to human cognition
4. **Simple Models Work**: For idealized tasks, simple networks succeed
5. **Theory Meets Practice**: Connects cognitive science, biology, and ML

---

**Course**: Cognitive Science (UC Berkeley Summer School)  
**Project Type**: Term Project  
**Language**: Python (PyTorch)  
**Last Updated**: December 2024

