# flower-classifier
This project implements a **flower image classifier** using **deep learning and pretrained CNN models** with PyTorch. It supports **training on custom datasets** and **making predictions on new images**. 

## Sample prediction
![Prediction](./prediction.png)

## Suported Models
- vgg11
- vgg13
- vgg16
- vgg19
- densenet121
- densenet169
- densenet201
- resnet18
- resnet34
- resnet50
- resnet101
- resnet152
- alexnet

# Scripts Usage
The scripts can be used to fine-tune different classification models on different datasets. See [notebook](./notes.ipynb)



## train.py
**Description:** Train a new network on a data set, and prints out training loss, validation loss, and validation accuracy as the network trains.

**Basic usage:** ```python train.py data_directory```

**Sample usage:**
```python
python train.py flowers --save_dir "checkpoints" --arch "vgg16" --learning_rate 0.001 --hidden_units 512 --epochs 10 --device cuda
```

**Options:**
- save_dir
- arch
- learning_rate
- hidden_units
- epochs
- device

## predict.py
**Description:** Predict flower name from an image with predict.py along with the probability of that name. That is, you'll pass in a single image /path/to/image and return the flower name and class probability.

**Basic usage:** ```python predict.py /path/to/image checkpoint```

**Sample usage:**
```python
python predict.py flowers/test/1/image_06743.jpg checkpoints/checkpoint_vgg16.pth --top_k 4 --category_names cat_to_name.json
```
**Options:**
- top_k
- category_names
- device


# Notes
- Special thanks to Udacity for providing the [Dataset](https://s3.amazonaws.com/content.udacity-data.com/nd089/flower_data.tar.gz).
- The models and libraries used are subject to their own license agreements.