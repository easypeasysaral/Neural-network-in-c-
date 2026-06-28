#ifndef ACTIVATIONS_H
#define ACTIVATIONS_H

#include "matrix.h"
#include <cmath>
#include <algorithm>

namespace nn
{

    inline Matrix sigmoid(const Matrix &m)
    {
        return m.map([](double x)
                     { return 1.0 / (1.0 + std::exp(-x)); });
    }

    inline Matrix sigmoid_derivative(const Matrix &m)
    {
        return m.map([](double x)
                     {
        double s = 1.0 / (1.0 + std::exp(-x));
        return s * (1.0 - s); });
    }

    inline Matrix relu(const Matrix &m)
    {
        return m.map([](double x)
                     { return x > 0.0 ? x : 0.0; });
    }

    inline Matrix relu_derivative(const Matrix &m)
    {
        return m.map([](double x)
                     { return x > 0.0 ? 1.0 : 0.0; });
    }

    inline Matrix softmax(const Matrix &m)
    {
        Matrix result(m.rows, m.cols);
        for (size_t i = 0; i < m.rows; ++i)
        {
            double maxValue = m(i, 0);
            for (size_t j = 1; j < m.cols; ++j)
            {
                maxValue = std::max(maxValue, m(i, j));
            }
            double sum = 0.0;
            for (size_t j = 0; j < m.cols; ++j)
            {
                result(i, j) = std::exp(m(i, j) - maxValue);
                sum += result(i, j);
            }
            for (size_t j = 0; j < m.cols; ++j)
            {
                result(i, j) /= sum;
            }
        }
        return result;
    }

    inline Matrix one_hot(size_t label, size_t size)
    {
        Matrix result(1, size);
        for (size_t i = 0; i < size; ++i)
        {
            result(0, i) = (i == label) ? 1.0 : 0.0;
        }
        return result;
    }

    inline double cross_entropy(const Matrix &output, const Matrix &target)
    {
        assert(output.rows == target.rows && output.cols == target.cols);
        double loss = 0.0;
        for (size_t i = 0; i < output.rows; ++i)
        {
            for (size_t j = 0; j < output.cols; ++j)
            {
                double predicted = std::max(1e-15, output(i, j));
                loss -= target(i, j) * std::log(predicted);
            }
        }
        return loss;
    }

} // namespace nn

#endif // ACTIVATIONS_H
