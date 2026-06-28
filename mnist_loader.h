#ifndef MNIST_LOADER_H
#define MNIST_LOADER_H

#include "matrix.h"
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nn
{

    inline uint32_t read_uint32(std::ifstream &stream)
    {
        uint32_t value = 0;
        stream.read(reinterpret_cast<char *>(&value), sizeof(value));
        value = ((value & 0xFF) << 24) | ((value & 0xFF00) << 8) | ((value & 0xFF0000) >> 8) |
                ((value & 0xFF000000) >> 24);
        return value;
    }

    inline std::vector<Matrix> load_mnist_images(const std::string &path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file)
        {
            throw std::runtime_error("Unable to open MNIST image file: " + path);
        }

        uint32_t magic = read_uint32(file);
        uint32_t count = read_uint32(file);
        uint32_t rows = read_uint32(file);
        uint32_t cols = read_uint32(file);

        if (magic != 0x00000803)
        {
            throw std::runtime_error("Invalid MNIST image file magic number");
        }

        std::vector<Matrix> images;
        images.reserve(count);
        for (uint32_t i = 0; i < count; ++i)
        {
            Matrix image(1, rows * cols);
            for (uint32_t j = 0; j < rows * cols; ++j)
            {
                unsigned char pixel;
                file.read(reinterpret_cast<char *>(&pixel), 1);
                image(0, j) = static_cast<double>(pixel) / 255.0;
            }
            images.push_back(std::move(image));
        }

        return images;
    }

    inline std::vector<uint8_t> load_mnist_labels(const std::string &path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file)
        {
            throw std::runtime_error("Unable to open MNIST label file: " + path);
        }

        uint32_t magic = read_uint32(file);
        uint32_t count = read_uint32(file);

        if (magic != 0x00000801)
        {
            throw std::runtime_error("Invalid MNIST label file magic number");
        }

        std::vector<uint8_t> labels(count);
        for (uint32_t i = 0; i < count; ++i)
        {
            unsigned char value;
            file.read(reinterpret_cast<char *>(&value), 1);
            labels[i] = value;
        }

        return labels;
    }

} // namespace nn

#endif // MNIST_LOADER_H
