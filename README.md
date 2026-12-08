## 1\. The idea and goals of the project.
Our project started with a challenge wheelchair users face when booking travel: finding an Airbnb that meets their accessibility needs. In one search in Madrid, applying the accessible filter narrowed the results from over 1,000 stays to 3\. Adding accessibility details is a separate step for hosts after they publish a listing, which may help explain why some features go undocumented. 

Our idea is to use deep learning to analyze the photos hosts already upload during listing setup and suggest relevant accessibility tags. Our prototype focuses on **step-free showers and grab bars** and generates a confidence score for each feature. 

The goal is to test how reliably the model can identify these features, reduce the work required from hosts, and help wheelchair users find suitable stays more easily. 
## 2\. A brief description of the data you used.
### **2.1 Task Definition and Annotation Criteria**
We formulated two independent image-level binary classification tasks:

* **Grab Bar:** Is a grab bar visible in the image?  
* **Step-free Shower:** Is the shower shown in the image step-free?

Each image could receive two independent labels according to the following annotation criteria:

| Label | Grab Bar | Step-free Shower |
| ----- | ----- | ----- |
| 1 (Positive) | A grab bar is visible. | The shower entrance has no raised step or threshold. |
| 0 (Negative) | No grab bar is visible. | A raised step or threshold is present. |
| U (Uncertain) | A visible object cannot be reliably identified as a grab bar. | The shower or its entrance is not sufficiently visible to determine whether it is step-free. |

Uncertain and missing labels are excluded from the corresponding binary classification task. An image can therefore contribute to one or both tasks.

### **2.2 Initial Dataset**

We initially used the bathroom subset of [Three datasets: bedroom, bathroom, and kitchen](https://zenodo.org/records/11072632), published on Zenodo. The subset contains 2,000 bathroom images originally sourced from Places365.

Since the original dataset was not specifically designed for accessibility recognition, we manually re-annotated the images according to our task definitions. The images were equally distributed among four team members, with each member responsible for annotating 500 images.

Our initial collection target was at least 500 samples per binary class. However, after completing the initial annotation, we found a significant shortage of positive samples for both accessibility features.

### **2.3 Targeted Dataset Expansion**

To address the shortage of positive samples, we expanded our dataset through three complementary approaches:

* **Public datasets and open data:** Additional images were collected from AccessDB, MMIS, RASSAR, Wikimedia Commons, and Tokyo Metropolitan Government Open Data.  
* **Web image collection:** Images were collected through manual Google Image searches and AI-assisted web image collection.  
* **Synthetic image generation:** Additional examples were generated using ComfyUI to supplement underrepresented accessibility features.

The additional images were screened and annotated according to the same task definitions and labeling criteria.

### **2.4 Final Dataset Composition**

Through targeted data collection, we expanded our dataset from 2,000 to 2,815 images, representing an increase of 815 images (40.8%).

| Task | Class | Initial Count | Final Count |
| ----- | ----- | ----- | ----- |
| Step-free Shower | Positive | 52 | 515 |
| Step-free Shower | Negative | 773 | 788 |
| Grab Bar | Positive | 114 | 525 |
| Grab Bar | Negative | 1,779 | 1,815 |

The number of positive samples increased approximately 9.9-fold for step-free showers and 4.6-fold for grab bars. As a result, we achieved our collection target of at least 500 samples per binary class.

However, the final dataset remained imbalanced, particularly for grab bar classification. This motivated our subsequent experiments with weighted loss, negative undersampling, and positive data augmentation.

[Download the dataset](https://drive.google.com/file/d/1c9bDblJIfMGY7MUZjiheQiOYBfLPXNyQ/view?usp=sharing)

### **2.5 Dataset Limitations**

The dataset contains images from diverse sources, including residential bathrooms, public accessible facilities, and synthetic images. Differences in environmental context, visual appearance, and image quality may introduce domain bias and affect generalization to real Airbnb listings.

Additionally, image-level classification is limited to observable visual evidence. The absence of an accessibility feature in an image does not necessarily indicate its absence from the entire bathroom, and visual recognition alone cannot verify compliance with accessibility standards.

## 3\. The structure and organization of the code

### **ResNet**

The notebook **`AccessBnB\_ResNet\_Balancing.ipynb`** runs the code with the modified ResNet model, including the two additonal heads. The notebook is divided into four parts. 

#### **Part 0 \- Preparing the project**

The model is imported in Part 0, in cell 3\. 

```python
from torchvision.models import resnet50, ResNet50\_Weights
```

The model imported is ResNet50. 

#### **Part 1 \- Organizing the data**

To preprocess the data, we needed to restructure the tensor following the structure (3,H,W): 3, referring to the RGB channels; H, W, referring to Height and Width. The Images were normalized with the formula: *x norm \= (x/255 \- mean) /std**.***  The images were resized to 224 x 224\. The values of the mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225) were established in the documentation of the ResNet model.  This preprocessing happens in the document  `data_preparation.py`. From it we import `AccessBnbDataset`. 

In Cell 4, the data that was labeled as “U” (unknown/undefined) was transformed into NaN.  We split the data into training, validation, and testing sets (70/15/15) in cell 5\.  Later, in Cell 5a, we undersampled the training set using the file `undersampling.py`, which reduces the number of photos with no accessibility features so the training data is more balanced. 

After the undersampling, we applied data augmentation to one class in the training set: images with grab bars. Each of these images got one augmented copy, doubling the class from 367 to 734 images. This happens in Cell 5a-2:

```python
augment \= T.Compose(\[  
   T.RandomHorizontalFlip(p=0.5),  
   T.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.95, 1.08)),  
   T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),  
\])
```
We changed: angle, position, flip, scale, light and color.  

During that part of the code, we imported matplotlib.pyplot library to visualize the data figures. We needed to be sure that the data was balanced and distributed before running the model. Cells like 5b, and 5c serve that function. 

#### 

#### **Part 2 \- The Model (Build)**

The model was modified in Cell 6\. We replaced ResNet-50's last layer (the one that classified the 1,000 ImageNet categories) with two heads, each a dense layer. Both heads receive the 2,048-value feature vector produced by ResNet, and each one outputs a single score for one feature: step free and grab bar.

```python
self.step\_free\_head \= nn.Linear(n\_features, 1) \# dense layer: 2048 features \-\> 1 score (binary 0/1)

self.grab\_bar\_head \= nn.Linear(n\_features, 1)\# dense layer: 2048 features \-\> 1 score (binary 0/1)
```
#### **Part 3 \- Train and evaluate** 

In Cell 8, we define the training loop: We used the Adam optimizer, we set the training runs for 40 epochs with the goal to map an overfitting (if any), and we defined the learning rate to halve when the validation loss stops improving after 2 epochs. The best model is saved. 

In Cell 10, we defined 0.5 as the threshold for a sigmoid function. Predicts every precision, and recall for the validation data set. Cell 11 calculates accuracy.

In the cell 12, we calculate the accuracy, precision, recall for the testing data set.   
 

### **DINOv2**

The notebook **`AccessBnb_Dino_Balancing.ipynb`** constructs a multi-label image classification model using DINOv2 as a pretrained feature extractor. The model predicts two accessibility features independently: step-free showers and grab bars.

#### **Part 1 – Organizing and Balancing the Data**

The dataset was divided into training, validation, and testing sets using a 70/15/15 split.

Similar to the ResNet implementation, we applied negative undersampling and positive data augmentation to address class imbalance.

* **Undersampling:** Reduced the number of negative training examples while preserving positive examples.  
* **Data augmentation:** Generated one augmented copy of each positive grab bar image with changes in angle, position, flip, scale, light and color.  
* **Unknown labels:** Labels marked as unknown (`U`) were excluded from the loss calculation through label masking.

The balancing process was applied only to the training set. The validation and test sets remained unchanged to allow consistent evaluation.

#### **Part 2 – Building the Model**

We used DINOv2 ViT-L/14 as the pretrained vision backbone. The backbone was frozen during training, allowing us to use its pretrained visual representations without updating its parameters.

The extracted features were passed into  four dense layers:

| Layer | Input Dimension | Output Dimension | Activation |
| ----- | ----- | ----- | ----- |
| Linear 1 | 1024 | 256 | ReLU |
| Linear 2 | 256 | 128 | ReLU |
| Linear 3 | 128 | 64 | ReLU |
| Linear 4 | 64 | 2 | None |

The final layer produces two independent logits:

* `step_free`: Whether the shower is step-free.  
* `grab_bar`: Whether a grab bar is visible in the image.

A sigmoid function converts each logit into a prediction score.

Since both accessibility features can appear in the same image, we use multi-label binary classification instead of mutually exclusive classification with softmax.

#### **Part 3 – Training and Evaluation**

The classification head was trained using binary cross-entropy loss with logits (`BCEWithLogitsLoss`).

A label mask was applied to exclude unknown labels from the loss calculation. This allows an image to contribute to the training of one accessibility feature even when its other label is unknown.

We explored three training strategies:

* **Baseline:** Original imbalanced training data with unweighted masked BCE loss.  
* **Weighted Loss:** Original imbalanced training data with positive class weights.  
* **Data Balancing:** Undersampled and augmented training data with unweighted masked BCE loss.

The final data-balanced model does not use additional class weights, as class imbalance is addressed directly through the training data.

During evaluation, a classification threshold of 0.5 was applied to the sigmoid scores. Unknown labels were excluded from the evaluation of their corresponding tasks.

The experimental results, training curves, evaluation reports, and predictions were saved in the `results/` directory for further analysis and comparison.

## 4\. Summary of results and key findings

The following results report task-level accuracy and positive-class precision and recall.

### **4.1 Model Architecture Improvement**

Our initial DINOv2 implementation used a smaller ViT-S backbone with a single linear classification layer. Although the model could identify some positive examples, its positive-class precision was relatively low.

We subsequently switched to a larger DINOv2 ViT-L backbone and introduced a four-layer classification head.

| Task | Metric | ViT-S \+ 1 Linear Layer | ViT-L \+ 4 Linear Layers |
| ----- | ----- | ----- | ----- |
| Step-free | Accuracy | 61.7% | 92% |
| Step-free | Precision | 29.8% | 84% |
| Step-free | Recall | 50.0% | 97% |
| Grab bar | Accuracy | 49.4% | 94% |
| Grab bar | Precision | 23.6% | 95% |
| Grab bar | Recall | 73.5% | 77% |

The updated model achieved substantially better classification performance, particularly in positive-class precision.

### **4.2 Effects of Weighted Loss**

To address class imbalance, we experimented with weighted binary cross-entropy loss, which assigns greater importance to positive examples during training.

| Task | Metric | Baseline | Weighted Loss |
| ----- | ----- | ----- | ----- |
| Step-free | Accuracy | 92% | 91% |
| Step-free | Precision | 84% | 82% |
| Step-free | Recall | 97% | 99% |
| Grab bar | Accuracy | 94% | 92% |
| Grab bar | Precision | 95% | 88% |
| Grab bar | Recall | 77% | 78% |

Weighted loss slightly increased positive-class recall for both accessibility features. However, this improvement came at the cost of lower precision.

The trade-off was particularly noticeable for grab bar classification, where precision decreased substantially while recall improved only slightly.

This suggests that increasing the importance of minority classes in the loss function does not necessarily improve overall classification performance.

### **4.3 Effects of Data Balancing**

As an alternative to weighted loss, we addressed class imbalance directly at the data level through negative undersampling and targeted positive data augmentation.

The data-balanced model was trained using unweighted masked binary cross-entropy loss.

| Task | Metric | Original Data | Balanced Data |
| ----- | ----- | ----- | ----- |
| Step-free | Accuracy | 92% | 93% |
| Step-free | Precision | 84% | 89% |
| Step-free | Recall | 97% | 95% |
| Grab bar | Accuracy | 94% | 92% |
| Grab bar | Precision | 95% | 89% |
| Grab bar | Recall | 77% | 77% |

Data balancing produced different effects on the two accessibility features.

For step-free shower classification, precision increased from 84% to 89%, while recall decreased slightly. The model became more conservative when predicting that a shower was step-free, resulting in fewer false positive predictions.

For grab bar classification, precision decreased from 95% to 89%, while recall remained unchanged. The model produced more false positives without detecting additional positive examples overall.

These results demonstrate that balancing the training data does not necessarily improve every label in a multi-label classification task.

### **4.4 ResNet50 vs. DINOv2**

We compared both the data-balanced  ResNet50 model and DINOv2 ViT-L model.

| Task | Metric | ResNet50 | DINOv2 |
| ----- | ----- | ----- | ----- |
| Step-free | Accuracy | 79% | 93% |
| Step-free | Precision | 69% | 89% |
| Step-free | Recall | 86% | 95% |
| Grab bar | Accuracy | 90% | 92% |
| Grab bar | Precision | 80% | 89% |
| Grab bar | Recall | 77% | 77% |

DINOv2 achieved higher reported accuracy and positive-class precision for both accessibility features, with the most substantial improvement observed in step-free shower classification.

For grab bar classification, DINOv2 improved precision while maintaining the same recall as ResNet50.

These results suggest that pretrained visual representations from DINOv2 are promising for recognizing accessibility features in bathroom images.

In addition to its stronger classification performance, DINOv2 also demonstrated an advantage in training efficiency.

### **4.5 Key Findings**

* **Model architecture:** The updated DINOv2 ViT-L model with a four-layer classification head achieved substantially better classification performance than the initial implementation.  
* **Training efficiency:** Using a frozen DINOv2 backbone and a lightweight trainable classification head resulted in short training times, enabling rapid experimentation with different training strategies.  
* **Weighted loss:** Increasing the importance of positive examples slightly improved recall but reduced precision, demonstrating a precision–recall trade-off.  
* **Data balancing:** Negative undersampling and positive data augmentation improved step-free shower classification but did not consistently improve grab bar classification.  
* **Model comparison:** The data-balanced DINOv2 model achieved higher reported accuracy and precision than ResNet50 for both accessibility features, while improving step-free recall and maintaining grab bar recall.  
* **Application-oriented evaluation:** Recall is particularly important for discovering existing but undocumented accessibility features. Precision remains necessary to ensure that the recommendations are reliable.  
* **Label-specific optimization:** No single training strategy achieved the best performance across all metrics and accessibility features. Different labels may benefit from different training strategies or classification thresholds.

## **5\. Group Contributions**

### **Collaborative Contributions**

All four team members participated in the initial data annotation process, labeling approximately 2,000 images. After identifying significant class imbalance in the dataset, each member contributed to collecting additional positive examples of accessibility features.

The team also worked together on model experimentation, result evaluation, discussion of model improvements, and preparation of the final presentation.

### **Individual Contributions**

* **Rouling:** Collected data, crafted the story, developed the solution, and built the demo.  
* **Yimu:** Frame the question, Annotation rules, Collated data, developed, trained  
* **Jayson:** Developed, trained, and evaluated the ResNet50 model and documented its implementation.  
* **Fang:** Developed, trained, and evaluated the DINOv2 model and documented its implementation.

