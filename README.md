# ALexNet_Architecture
An AlexNet-style convolutional neural network, adapted to 28x28 grayscale images and trained to classify the 10 clothing categories of Fashion-MNIST.
# AlexNet on Fashion-MNIST (Keras)

An AlexNet-style convolutional neural network, adapted to 28×28 grayscale images and trained to classify the 10 clothing categories of Fashion-MNIST. It reaches **89.14% test accuracy**.

AlexNet (Krizhevsky, Sutskever and Hinton, 2012) won the ImageNet competition with 227×227 color images and 1,000 classes. This project keeps its structure (five convolution layers, three max-pooling layers, large fully connected layers) and shrinks the input to fit Fashion-MNIST. It is a learning project: the model is much bigger than this dataset needs.

## Highlights

| | |
|---|---|
| Test accuracy | **89.14%** (loss 0.3060) |
| Trainable parameters | 25,664,962 (about 98 MB) |
| Training | 18 epochs run, best weights from epoch 8 (early stopping) |
| Speed | about 5 seconds per epoch on Google Colab |

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist): 60,000 training and 10,000 test images, 28×28 grayscale, 10 classes.

| Label | Class | Label | Class |
|---|---|---|---|
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

Preprocessing: pixels are divided by 255 (range 0 to 1), and the labels are one-hot encoded with `keras.utils.to_categorical`.

## Architecture

All convolution and pooling layers use `padding="same"`.

| # | Layer | Filters / Units | Kernel | Strides | Activation | Output shape |
|---|---|---|---|---|---|---|
| 1 | Conv2D | 96 | 11×11 | 4 | ReLU | 7×7×96 |
| 2 | MaxPooling2D | - | 3×3 | 2 | - | 4×4×96 |
| 3 | Conv2D | 256 | 5×5 | 1 | ReLU | 4×4×256 |
| 4 | MaxPooling2D | - | 3×3 | 2 | - | 2×2×256 |
| 5 | Conv2D | 384 | 3×3 | 1 | ReLU | 2×2×384 |
| 6 | Conv2D | 384 | 3×3 | 1 | ReLU | 2×2×384 |
| 7 | Conv2D | 256 | 3×3 | 1 | ReLU | 2×2×256 |
| 8 | MaxPooling2D | - | 3×3 | 2 | - | 1×1×256 |
| 9 | Flatten | - | - | - | - | 256 |
| 10 | Dense | 4096 | - | - | ReLU | 4096 |
| 11 | Dense | 4096 | - | - | ReLU | 4096 |
| 12 | Dense | 1000 | - | - | ReLU | 1000 |
| 13 | Dense | 10 | - | - | Softmax | 10 |

**Differences from the original AlexNet:** 28×28×1 input instead of 227×227×3, no Local Response Normalization, no Dropout, no grouped convolutions (the original split the network across two GPUs), Adam instead of SGD, and an extra 1000-unit hidden layer before the 10-class output.

## Training setup

| Setting | Value |
|---|---|
| Optimizer | Adam (default learning rate 0.001) |
| Loss | categorical crossentropy (one-hot labels) |
| Batch size | 512 |
| Maximum epochs | 100 |
| Early stopping | patience 10 on validation loss, best weights restored |
| Hardware | Google Colab |

## Results

Key epochs from the training log:

| Epoch | Train acc | Train loss | Val acc | Val loss | |
|---|---|---|---|---|---|
| 1 | 52.97% | 1.1089 | 78.65% | 0.5784 | |
| 5 | 89.65% | 0.2816 | 87.76% | 0.3408 | |
| **8** | 91.47% | 0.2327 | 89.14% | **0.3060** | best validation loss (restored) |
| 15 | 94.12% | 0.1553 | **90.20%** | 0.3200 | best validation accuracy |
| 18 | 95.18% | 0.1289 | 89.33% | 0.3568 | training stopped |

**Observations**
- After epoch 8, training accuracy keeps rising while validation loss rises too. The model is overfitting, which is expected for 25 million parameters on 60,000 small images.
- Early stopping watches validation loss, so it restored the weights from epoch 8. Validation accuracy was higher at epoch 15 (90.20%), but the loss was worse.
- The test set was also used as the validation set during training, so the 89.14% is slightly optimistic. A separate validation split would give a cleaner estimate.

## Ideas to improve it

- Add `Dropout(0.5)` after the large Dense layers, as the original AlexNet did.
- Add data augmentation (small shifts and zooms) and `BatchNormalization`.
- Use a separate validation split, and a learning-rate schedule such as `ReduceLROnPlateau`.
- Try smaller Dense layers. Most of the 25 million parameters sit in the two 4096-unit layers.

## Usage

```python
import numpy as np
import keras
from PIL import Image

class_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

model = keras.models.load_model("CNN_ALexNet.keras", compile=False)

img = Image.open("photo.jpg").convert("L").resize((28, 28))
arr = np.array(img) / 255.0       # if the photo has a white background, use (255 - np.array(img)) / 255.0
probs = model.predict(arr.reshape(1, 28, 28, 1))[0]

print(class_names[int(np.argmax(probs))], f"{probs.max() * 100:.1f}%")
```

Fashion-MNIST items are light on a dark background, so photos with a light background need to be inverted first. Real photos also look different from the dataset images, so expect lower accuracy than the test score.

## Run it yourself

1. Open the notebook in Google Colab (or Jupyter).
2. Run all cells. The dataset downloads automatically through Keras.
3. The trained model is saved as `CNN_ALexNet.keras`.

## Project files

```
.
├── [your_notebook_name].ipynb     training notebook
├── images/                        plots and screenshots
└── README.md
```

**About the model file:** it is not stored in this repository, because GitHub rejects files over 100 MB. Saving with `model.save("CNN_ALexNet.keras", include_optimizer=False)` makes the file about three times smaller. Run the notebook to train it again.

## Requirements

- Python 3.10 or newer
- keras with a backend such as tensorflow
- numpy, pillow, matplotlib

```
pip install keras tensorflow numpy pillow matplotlib
```

## Reference

Krizhevsky, A., Sutskever, I., Hinton, G. E. (2012). *ImageNet Classification with Deep Convolutional Neural Networks.* Advances in Neural Information Processing Systems (NeurIPS).

## License

[Choose a license, for example MIT.]

## Authour

Mohamed Hany Abada, Machine Learning Engineer and Data Analyst
