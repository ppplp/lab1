import numpy as np
import matplotlib.pyplot as plt

from grader_contracts.numpy_tasks import (
    BinarizeInput, ChessInput, EllipseInput, MatrixInput, MatrixStatistics,
    MatrixVectorBatchInput, OneHotInput, RandomMatrixInput, RectangleInput,
    TimeSeriesInput, TimeSeriesStatistics,
)


def sum_prod(data: MatrixVectorBatchInput) -> np.ndarray:
    matrices, vectors = np.asarray(data.matrices), np.asarray(data.vectors)
    if len(matrices) != len(vectors):
        raise ValueError("Количество матриц и векторов должно совпадать")
    if len(matrices) == 0:
        raise ValueError("Наборы матриц и векторов не должны быть пустыми")
    products = np.matmul(matrices, vectors)
    return np.sum(products, axis=0)


def binarize(data: BinarizeInput) -> np.ndarray:
    matrix, threshold = np.asarray(data.matrix), data.threshold
    return (matrix > threshold).astype(int)


def unique_rows(data: MatrixInput) -> list[list[float]]:
    matrix = np.asarray(data.matrix)
    return [np.unique(row).tolist() for row in matrix]


def unique_columns(data: MatrixInput) -> list[list[float]]:
    matrix = np.asarray(data.matrix)
    return [np.unique(matrix[:, column]).tolist() for column in range(matrix.shape[1])]


def matrix_statistics(data: RandomMatrixInput) -> MatrixStatistics:
    rows, columns, mean, std, seed = data.rows, data.columns, data.mean, data.std, data.seed
    rng = np.random.default_rng(seed)
    matrix = rng.normal(loc=mean, scale=std, size=(rows, columns))
    return MatrixStatistics(
        matrix=matrix,
        row_means=np.mean(matrix, axis=1),
        column_means=np.mean(matrix, axis=0),
        row_variances=np.var(matrix, axis=1),
        column_variances=np.var(matrix, axis=0),
    )


def plot_matrix_statistics(statistics: MatrixStatistics) -> None:
    """Строит отдельные гистограммы значений каждой строки и каждого столбца."""
    matrix = np.asarray(statistics.matrix)
    for index, row in enumerate(matrix):
        plt.figure()
        plt.hist(row)
        plt.title(f"Гистограмма строки {index}")
        plt.xlabel("Значение")
        plt.ylabel("Частота")
    for index, column in enumerate(matrix.T):
        plt.figure()
        plt.hist(column)
        plt.title(f"Гистограмма столбца {index}")
        plt.xlabel("Значение")
        plt.ylabel("Частота")
    plt.show()


def chess(data: ChessInput) -> np.ndarray:
    rows, columns, first, second = data.rows, data.columns, data.first, data.second
    indices = np.indices((rows, columns)).sum(axis=0)
    return np.where(indices % 2 == 0, first, second)


def draw_rectangle(data: RectangleInput) -> np.ndarray:
    width, height = data.width, data.height
    image_height, image_width = data.image_height, data.image_width
    shape_color, background_color = data.shape_color, data.background_color
    image = np.empty((image_height, image_width, 3), dtype=np.uint8)
    image[:] = background_color
    x_start = (image_width - width) // 2
    y_start = (image_height - height) // 2
    image[y_start:y_start + height, x_start:x_start + width] = shape_color
    return image


def draw_ellipse(data: EllipseInput) -> np.ndarray:
    semi_axis_x, semi_axis_y = data.semi_axis_x, data.semi_axis_y
    image_height, image_width = data.image_height, data.image_width
    shape_color, background_color = data.shape_color, data.background_color
    image = np.empty((image_height, image_width, 3), dtype=np.uint8)
    image[:] = background_color
    y, x = np.ogrid[:image_height, :image_width]
    center_x = (image_width - 1) / 2
    center_y = (image_height - 1) / 2
    inside = ((x - center_x) / semi_axis_x) ** 2 + ((y - center_y) / semi_axis_y) ** 2 <= 1
    image[inside] = shape_color
    return image


def analyze_time_series(data: TimeSeriesInput) -> TimeSeriesStatistics:
    values, window = np.asarray(data.values, dtype=float), data.window
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Временной ряд должен быть непустым одномерным массивом")
    if window < 1 or window > len(values):
        raise ValueError("Размер окна должен быть от 1 до длины ряда")

    maxima = np.where((values[1:-1] > values[:-2]) & (values[1:-1] > values[2:]))[0] + 1
    minima = np.where((values[1:-1] < values[:-2]) & (values[1:-1] < values[2:]))[0] + 1
    moving_average = np.convolve(values, np.ones(window) / window, mode="valid")
    return TimeSeriesStatistics(
        mean=float(np.mean(values)),
        variance=float(np.var(values)),
        std=float(np.std(values)),
        local_maxima_indices=maxima,
        local_minima_indices=minima,
        moving_average=moving_average,
    )


def one_hot(data: OneHotInput) -> np.ndarray:
    labels = np.asarray(data.labels, dtype=int)
    class_count = data.class_count
    if labels.ndim != 1:
        raise ValueError("Метки должны быть одномерным вектором")
    if np.any(labels < 0):
        raise ValueError("Метки классов должны быть неотрицательными")
    columns = int(labels.max()) + 1 if class_count is None and labels.size else (class_count or 0)
    if class_count is not None:
        columns = class_count
        if labels.size and np.any(labels >= columns):
            raise ValueError("Метка класса выходит за пределы class_count")
    result = np.zeros((len(labels), columns), dtype=int)
    if labels.size:
        result[np.arange(len(labels)), labels] = 1
    return result
