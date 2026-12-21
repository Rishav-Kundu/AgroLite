# AgroLite

**An Offline-First GenAI-Powered Agricultural Advisory System**

AgroLite aims to provide farmers with crop recommendations, fertilizer recommendations and plant disease detection through an integrated AI-powered application.

## Current Research Progress

### 1. Crop Recommendation

**Base model:** Qwen3-4B  
**Fine-tuning technique:** QLoRA  
**Training examples:** 1,540  
**Validation examples:** 330  
**Independent test examples:** 330

The model uses the following input parameters:

- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Humidity
- Soil pH
- Rainfall

**Target:** Crop label (22 crop categories).

### 2. Experimental Results

| Metric | Original Model | Fine-tuned Model |
|---|---:|---:|
| Independent test accuracy | 0% | 36.67% |
| Output parse rate | 4.24% | 77.88% |

Fine-tuned model results:
- Correct top-1 predictions: 121/330.
- Validly parsed outputs: 257/330.
- Unparseable outputs: 73/330.

The earlier 10-example pilot experiment also showed a strong prediction bias towards Mango (7/10), Maize (2/10) and Mungbean (1/10).

The correct crop appeared in the top three predictions in 1 out of 10 pilot examples. This is separate from the 330-example independent test.

Average response time in the pilot experiment was approximately 6.5 seconds.

### 3. Key Observations

- QLoRA fine-tuning improved crop prediction accuracy compared with the original baseline.
- Output formatting improved substantially.
- Prediction accuracy remains insufficient for dependable real-world agricultural recommendations.
- The model showed a tendency to favour certain crop categories in the pilot experiment.
- Further improvements are required in prompting, training data quality, output validation and agricultural knowledge grounding.

### 4. Fertilizer Recommendation

The fertilizer dataset has been analysed and preprocessed into training, validation and test splits.

Input parameters:
- Crop label
- N, P, K
- Temperature
- Humidity
- Soil pH
- Rainfall

Target: Fertilizer category.

The N_status, P_status and K_status columns were excluded from the model inputs to reduce potential target leakage.

Fertilizer model fine-tuning and evaluation are pending.

### 5. Plant Disease Detection

Planned approach: MobileNetV2-based Convolutional Neural Network (CNN).

The model will be trained or fine-tuned to identify plant diseases from leaf images.

### 6. Planned System Architecture

- Crop recommendation: Qwen3-4B with QLoRA.
- Fertilizer recommendation: GenAI-based recommendation model.
- Plant disease detection: MobileNetV2 CNN.
- Backend: Python and FastAPI.
- AI orchestration: Python workflow initially, with LangGraph as a possible extension.
- Frontend: React / React Native.
- Deployment goal: Offline-first Android application.

### 7. Future Work

1. Improve crop recommendation accuracy.
2. Resolve invalid and inconsistent model outputs.
3. Train and evaluate the fertilizer recommendation model.
4. Develop the plant disease detection model.
5. Integrate all three modules into a unified pipeline.
6. Explore model quantisation and mobile deployment.
7. Develop an offline agricultural knowledge base and conversational advisory system.

**Research status:** Crop QLoRA experimentation completed at an initial stage; fertilizer model and disease detection module are under development.
