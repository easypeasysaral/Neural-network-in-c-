#ifndef LAYER_H
#define LAYER_H

#include "activations.h"
#include <memory>

namespace nn
{

    class Layer
    {
    public:
        virtual Matrix forward(const Matrix &input) = 0;
        virtual Matrix backward(const Matrix &output_gradient, double learning_rate) = 0;
        virtual ~Layer() = default;
    };

    class Dense : public Layer
    {
    public:
        Dense(size_t input_size, size_t output_size)
            : weights(Matrix::random(input_size, output_size, -0.5, 0.5)),
              bias(1, output_size, 0.0) {}

        Matrix forward(const Matrix &input) override
        {
            this->input = input;
            output = input * weights;
            for (size_t j = 0; j < output.cols; ++j)
            {
                output(0, j) += bias(0, j);
            }
            return output;
        }

        Matrix backward(const Matrix &output_gradient, double learning_rate) override
        {
            Matrix weights_t = weights.transpose();
            Matrix input_gradient = output_gradient * weights_t;

            Matrix weight_gradients = input.transpose() * output_gradient;
            weights = weights - weight_gradients * learning_rate;
            bias = bias - output_gradient * learning_rate;

            return input_gradient;
        }

    private:
        Matrix weights;
        Matrix bias;
        Matrix input;
        Matrix output;
    };

} // namespace nn

#endif // LAYER_H
