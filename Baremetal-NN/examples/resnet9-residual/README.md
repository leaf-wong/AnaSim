# ResNet-9 Example

An example ResNet network with eight conv layers and one fully-connected layer.

## Initial setup

```bash
mkdir ./example/resnet9-residual/build/
cd ./example/resnet9-residual/build/
cmake ..
```

## Quantization and Error-Aware Training module


cd ./example/resnet9-residual/module_unfixed_sample_error.py


## Generating random model weights

```bash
cd ./example/resnet9-residual/
python ./scripts/run.py
```

The script will generate a `model.pth` file and a `model.bin` file.

## Compiling and running the program

```bash
cd ./example/resnet9-residual/build/
cmake --build . && ./mlp
```


