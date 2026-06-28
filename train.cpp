#include "activations.h"
#include "mnist_loader.h"
#include "network.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>

int main()
{
    const std::string train_images = "Data/train-images.idx3-ubyte";
    const std::string train_labels = "Data/train-labels.idx1-ubyte";

    try
    {
        auto images = nn::load_mnist_images(train_images);
        auto labels = nn::load_mnist_labels(train_labels);

        if (images.size() != labels.size())
        {
            throw std::runtime_error("Image and label count mismatch");
        }

        std::vector<size_t> layer_sizes = {784, 128, 64, 10};
        nn::Network network(layer_sizes);
        double learning_rate = 0.01;
        size_t epochs = 5;
        size_t batch_size = 32;

        std::vector<size_t> indices(images.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::mt19937 rng(static_cast<unsigned>(std::chrono::system_clock::now().time_since_epoch().count()));

        for (size_t epoch = 0; epoch < epochs; ++epoch)
        {
            std::shuffle(indices.begin(), indices.end(), rng);
            double epoch_loss = 0.0;

            for (size_t start = 0; start < images.size(); start += batch_size)
            {
                size_t end = std::min(start + batch_size, images.size());
                for (size_t idx = start; idx < end; ++idx)
                {
                    const auto &image = images[indices[idx]];
                    auto target = nn::one_hot(labels[indices[idx]], 10);
                    auto output = network.predict(image);
                    epoch_loss += nn::cross_entropy(output, target);

                    auto gradient = output - target;
                    network.backward(gradient, learning_rate);
                }
            }

            std::cout << "Epoch " << epoch + 1 << "/" << epochs
                      << " - Loss: " << epoch_loss / images.size() << std::endl;
        }
    }
    catch (const std::exception &ex)
    {
        std::cerr << "Error: " << ex.what() << std::endl;
        return 1;
    }

    return 0;
}
