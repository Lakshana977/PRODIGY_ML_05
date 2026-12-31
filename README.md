# Task-05: Food Recognition and Calorie Estimation

Recognises pizza, steak and sushi from a photo and gives a rough calorie estimate.

## Dataset
A subset of [Food-101](https://www.kaggle.com/dansbecker/food-101) with 3 of its 101 classes: 450 training and 150 test images, from [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning). The script downloads it automatically.

## How to run
```bash
pip install -r requirements.txt
python food_calories.py
python food_calories.py photo.jpg 2
```
The last command checks your own photo, where 2 is the number of servings.

## Method
1. Extract image features with MobileNet pre-trained on ImageNet (transfer learning).
2. Train a logistic regression classifier on those features.
3. Look up the typical calories for the predicted food.

## Calorie values used
| Food | Serving | Approx. calories |
|---|---|---|
| Pizza | 1 slice | 285 |
| Steak | 100 g | 270 |
| Sushi | 6 pieces | 250 |

## Results
Accuracy on 150 test images: **97.3%**

![Confusion matrix](confusion_matrix.png)

![Sample predictions](sample_predictions.png)

## Limitations
- Only 3 food classes. Any other food will be wrongly labelled as one of them.
- Calories are typical values, not measured from the photo. The number of servings is entered by the user.
