To run this method use the following cmd:
```
python3 main.py --ratio <pruning ratio> --epochs <num of epochs that the model's masks will be trained>
```

Currently, it only supports Resnet50 Pretrained by ImageNet. To add more supporting models, we need to use or created new custom layers that like the one in custom_layers.py. And change the code in the models to be able work with the layers.
