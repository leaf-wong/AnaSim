# YOLOv2 Example

An example YOLOv2 network with darknet19 backbone.

## Initial setup

```bash
mkdir ./example/darknet19/build/
cd ./example/darknet19/build/
cmake ..
```

## Quantization and Error-Aware Training module

./example/darknet19/module_unfixed_sample_error.py

## Generating model weights

```bash
cd ./example/darknet19/
python ./scripts/run.py
```

The script will generate a `model.pth` file and a `model.bin` file.

## Compiling and running the program

```bash
cd ./example/darknet19/build/
cmake --build . && ./mlp
```


