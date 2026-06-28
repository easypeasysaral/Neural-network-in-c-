# NeuralNetworkInCPP

Simple C++ neural network example that loads MNIST data and trains a small dense network.

## Project layout

- `matrix.h` — basic matrix operations and utilities
- `activations.h` — activation functions and loss helper
- `layer.h` — dense layer implementation
- `network.h` — feedforward network container
- `mnist_loader.h` — MNIST binary reader
- `train.cpp` — training loop
- `Makefile` — build target
- `Data/` — expected location for MNIST files

## Requirements

- C++ compiler with C++17 support (`g++`, `clang++`, or compatible)
- MNIST dataset files in `Data/`

## Expected MNIST files

Place these files inside `Data/`:

- `Data/train-images.idx3-ubyte`
- `Data/train-labels.idx1-ubyte`
- (optional) `Data/t10k-images.idx3-ubyte`
- (optional) `Data/t10k-labels.idx1-ubyte`

The current code uses the training set files.

## Build

From `d:\Projects\NeuralNetworkInCPP`:

```powershell
make
```

If `make` is unavailable, compile directly:

```powershell
g++ -std=c++17 -O2 -Wall -Wextra train.cpp -o train.exe
```

## Run

```powershell
.\train.exe
```

If using a Unix-like shell:

```bash
./train
```

## Notes

- The code currently runs for 5 epochs with batch size 32.
- Training output prints one loss line per epoch.
- The first epoch loss should start near `2.3`, which is expected for an untrained 10-class network.

## Adjustments

To change training parameters, edit `train.cpp`:

- `epochs`
- `batch_size`
- `learning_rate`
- network layer sizes in `layer_sizes`
