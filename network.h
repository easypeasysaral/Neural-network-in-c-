#ifndef NETWORK_H
#define NETWORK_H

#include "layer.h"
#include <memory>
#include <vector>

namespace nn
{

    class Network
    {
    public:
        explicit Network(const std::vector<size_t> &layer_sizes)
        {
            for (size_t i = 1; i < layer_sizes.size(); ++i)
            {
                layers.emplace_back(std::make_unique<Dense>(layer_sizes[i - 1], layer_sizes[i]));
            }
        }

        Matrix forward(const Matrix &input)
        {
            Matrix result = input;
            for (auto &layer : layers)
            {
                result = layer->forward(result);
            }
            return result;
        }

        Matrix predict(const Matrix &input)
        {
            return softmax(forward(input));
        }

        Matrix backward(const Matrix &gradient, double learning_rate)
        {
            Matrix result = gradient;
            for (auto it = layers.rbegin(); it != layers.rend(); ++it)
            {
                result = (*it)->backward(result, learning_rate);
            }
            return result;
        }

    private:
        std::vector<std::unique_ptr<Layer>> layers;
    };

} // namespace nn

#endif // NETWORK_H
