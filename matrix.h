#ifndef MATRIX_H
#define MATRIX_H

#include <cassert>
#include <cmath>
#include <functional>
#include <iostream>
#include <random>
#include <vector>

namespace nn
{

    struct Matrix
    {
        size_t rows;
        size_t cols;
        std::vector<double> data;

        Matrix(size_t r = 0, size_t c = 0, double value = 0.0)
            : rows(r), cols(c), data(r * c, value) {}

        double &operator()(size_t i, size_t j)
        {
            assert(i < rows && j < cols);
            return data[i * cols + j];
        }

        double operator()(size_t i, size_t j) const
        {
            assert(i < rows && j < cols);
            return data[i * cols + j];
        }

        static Matrix random(size_t r, size_t c, double min = -1.0, double max = 1.0);
        Matrix transpose() const;
        Matrix operator+(const Matrix &other) const;
        Matrix operator-(const Matrix &other) const;
        Matrix operator*(const Matrix &other) const;
        Matrix operator*(double scalar) const;
        Matrix hadamard(const Matrix &other) const;
        Matrix map(const std::function<double(double)> &fn) const;
        std::vector<double> to_vector() const;
    };

    Matrix operator*(double scalar, const Matrix &matrix);
    std::ostream &operator<<(std::ostream &os, const Matrix &matrix);

    inline Matrix Matrix::random(size_t r, size_t c, double min, double max)
    {
        Matrix m(r, c);
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<double> dist(min, max);
        for (auto &x : m.data)
        {
            x = dist(gen);
        }
        return m;
    }

    inline Matrix Matrix::transpose() const
    {
        Matrix result(cols, rows);
        for (size_t i = 0; i < rows; ++i)
        {
            for (size_t j = 0; j < cols; ++j)
            {
                result(j, i) = (*this)(i, j);
            }
        }
        return result;
    }

    inline Matrix Matrix::operator+(const Matrix &other) const
    {
        assert(rows == other.rows && cols == other.cols);
        Matrix result(rows, cols);
        for (size_t i = 0; i < data.size(); ++i)
        {
            result.data[i] = data[i] + other.data[i];
        }
        return result;
    }

    inline Matrix Matrix::operator-(const Matrix &other) const
    {
        assert(rows == other.rows && cols == other.cols);
        Matrix result(rows, cols);
        for (size_t i = 0; i < data.size(); ++i)
        {
            result.data[i] = data[i] - other.data[i];
        }
        return result;
    }

    inline Matrix Matrix::operator*(const Matrix &other) const
    {
        assert(cols == other.rows);
        Matrix result(rows, other.cols);
        for (size_t i = 0; i < rows; ++i)
        {
            for (size_t j = 0; j < other.cols; ++j)
            {
                double sum = 0.0;
                for (size_t k = 0; k < cols; ++k)
                {
                    sum += (*this)(i, k) * other(k, j);
                }
                result(i, j) = sum;
            }
        }
        return result;
    }

    inline Matrix Matrix::operator*(double scalar) const
    {
        Matrix result(rows, cols);
        for (size_t i = 0; i < data.size(); ++i)
        {
            result.data[i] = data[i] * scalar;
        }
        return result;
    }

    inline Matrix Matrix::hadamard(const Matrix &other) const
    {
        assert(rows == other.rows && cols == other.cols);
        Matrix result(rows, cols);
        for (size_t i = 0; i < data.size(); ++i)
        {
            result.data[i] = data[i] * other.data[i];
        }
        return result;
    }

    inline Matrix Matrix::map(const std::function<double(double)> &fn) const
    {
        Matrix result(rows, cols);
        for (size_t i = 0; i < data.size(); ++i)
        {
            result.data[i] = fn(data[i]);
        }
        return result;
    }

    inline std::vector<double> Matrix::to_vector() const
    {
        return std::vector<double>(data.begin(), data.end());
    }

    inline Matrix operator*(double scalar, const Matrix &matrix)
    {
        return matrix * scalar;
    }

    inline std::ostream &operator<<(std::ostream &os, const Matrix &matrix)
    {
        for (size_t i = 0; i < matrix.rows; ++i)
        {
            for (size_t j = 0; j < matrix.cols; ++j)
            {
                os << matrix(i, j);
                if (j + 1 < matrix.cols)
                {
                    os << " ";
                }
            }
            if (i + 1 < matrix.rows)
            {
                os << "\n";
            }
        }
        return os;
    }

} // namespace nn

#endif // MATRIX_H
