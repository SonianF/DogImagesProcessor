"""
Модуль image_processing.py

Реализация интерфейса IImageProcessing с использованием библиотеки OpenCV.

Содержит класс ImageProcessing, предоставляющий методы для обработки изображений:
- свёртка изображения с ядром
- преобразование RGB-изображения в оттенки серого
- гамма-коррекция
- обнаружение границ (оператор Кэнни)
- обнаружение углов (алгоритм Харриса)
- обнаружение окружностей (метод пока не реализован)

Модуль предназначен для учебных целей (лабораторная работа по курсу "Технологии программирования на Python").
"""

import cv2

import interfaces

import numpy as np


class ImageProcessing(interfaces.IImageProcessing):
    """
    Реализация интерфейса IImageProcessing с использованием библиотеки OpenCV.

    Предоставляет методы для обработки изображений, включая свёртку, преобразование
    в оттенки серого, гамма-коррекцию, а также обнаружение границ, углов и окружностей.

    Методы:
        _convolution(image, kernel): Выполняет свёртку изображения с ядром.
        _rgb_to_grayscale(image): Преобразует RGB-изображение в оттенки серого.
        _gamma_correction(image, gamma): Применяет гамма-коррекцию.
        edge_detection(image): Обнаруживает границы (Canny).
        corner_detection(image): Обнаруживает углы (Harris).
        circle_detection(image): Обнаруживает окружности (HoughCircles).
    """


    def _convolution(self, image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """
        Выполняет свёртку изображения с заданным ядром.

        Args:
            image (np.ndarray): Входное изображение.
            kernel (np.ndarray): Ядро свёртки.

        Returns:
            np.ndarray: Результат применения свёртки к изображению.
        """
        height, width = image.shape[:2]
        k_height, k_width = kernel.shape

        pad_height = k_height//2
        pad_width = k_width//2

        result_image = np.zeros_like(image, dtype=np.float32)

        if image.ndim==2:
            channels = 1
            padded_image = np.pad(image, ((pad_height, pad_height), (pad_width, pad_width)), mode='constant', constant_values=0)
        elif image.ndim==3:
            channels = image.shape[2]
            padded_image =  np.pad(image, ((pad_height, pad_height), (pad_width, pad_width), (0,0)), mode='constant', constant_values=0)
        else:
            raise ValueError("Недопустимая размерность изображения.")

        for y in range(k_height):
            for x in range(k_width):
                if channels == 1:
                    region = padded_image[y:y + height, x:x + width]
                    result_image += kernel[y, x] * region
                else:
                    region = padded_image[y:y + height, x:x + width, :]
                    result_image += kernel[y, x] * region
        return np.clip(result_image, 0, 255)



    def _rgb_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Преобразует RGB-изображение в оттенки серого.

        Args:
            image (np.ndarray): Входное RGB-изображение.

        Returns:
            np.ndarray: Изображение в оттенках серого.
        """
        blue = image[:, :, 0]
        green = image[:, :, 1]
        red = image[:, :, 2]

        weights = [0.2989, 0.5870, 0.1140]
        gray = weights[0]*blue + weights[1]*green + weights[2]*red
        return gray.astype(np.uint8)


    def _gamma_correction(self, image: np.ndarray, gamma: float) -> np.ndarray:
        """
        Применяет гамма-коррекцию к изображению.

        Args:
            image (np.ndarray): Входное изображение.
            gamma (float): Значение гамма-коррекции.

        Returns:
            np.ndarray: Изображение после гамма-коррекции.
        """
        normalized_image = image / 255
        corrected = np.power(normalized_image, gamma)
        corrected = np.uint8(corrected * 255)
        return corrected

    def _gauss_kernel(self, sigma: float = 1) -> np.ndarray:
        """
        Метод генерации гауссова ядра
        (свертка с таким ядром дает сглаживание шумов)

        Args:
            sigma (float): значение параметра отклонения (по умолчанию 1)
        Returns:
            np.ndarray: Матрица гауссова ядра
        """
        kernel_size = 2 * int(3 * sigma) + 1
        ax = np.arange(-kernel_size // 2 + 1, kernel_size // 2 + 1)
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(np.power(xx, 2) + np.power(yy, 2) / (2. * np.power(sigma, 2))))
        return kernel / np.sum(kernel)

    @staticmethod
    def gauss_kernel(sigma: float = 1) -> np.ndarray:
        """
        Инициализация гауссовского ядра для подготовки изображения к выделению границ
        (свертка с таким ядром дает сглаживание шумов)

        Args:
            sigma (float): значение параметра отклонения (по умолчанию 1)
        Returns:
            np.ndarray: Матрица гауссова ядра
        """
        kernel_size = 2 * int(3 * sigma) + 1
        ax = np.arange(-kernel_size // 2 + 1, kernel_size // 2 + 1)
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx ** 2 + yy ** 2) / (2. * sigma ** 2))
        return kernel / np.sum(kernel)

    def edge_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Выполняет обнаружение границ на изображении.

        Args:
            image (np.ndarray): Входное изображение.

        Returns:
            np.ndarray: Изображение с выделенными границами.
        """
        if image.ndim!=3:
            raise ValueError("Недопустимая размерность изображения (ожидается цветное изображение).")
        gray = self._rgb_to_grayscale(image)

        # создание Гауссового ядра
        kernel = self.gauss_kernel()

        # применение свертки с гауссовым ядром
        convoluted = self._convolution(gray, kernel)

        sobel_kernel_x = np.array([
            [1, 0, -1],
            [2, 0, -2],
            [1, 0, -1],
        ])

        sobel_kernel_y = sobel_kernel_x.transpose()
        sobel_x = self._convolution(convoluted, sobel_kernel_x)
        sobel_y = self._convolution(convoluted, sobel_kernel_y)

        gradient = np.sqrt(np.power(sobel_x, 2) + np.power(sobel_y, 2)).astype(np.float_)

        threshold = 0.22 * gradient.max()
        binary_mask = (gradient > threshold).astype(np.uint8)
        result = binary_mask * 255

        return result

    def edge_detection_cv(self, image: np.ndarray) -> np.ndarray:
        """
        Выполняет обнаружение границ на изображении.

        Использует оператор Кэнни (cv2.Canny) для выделения границ.
        Предварительно изображение преобразуется в оттенки серого.

        Args:
            image (np.ndarray): Входное изображение (RGB).

        Returns:
            np.ndarray: Одноканальное изображение с выделенными границами.
        """
        gray = self._rgb_to_grayscale(image)
        edges = cv2.Canny(gray, 100, 200)
        return edges


    def corner_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Выполняет обнаружение углов на изображении.

        Args:
            image (np.ndarray): Входное изображение.

        Returns:
            np.ndarray: Изображение с выделенными углами.
        """
        result_image = image.copy()
        gray = self._rgb_to_grayscale(image)
        gray = np.float32(gray)

        # фильтр собеля (расчет градиентов по X и Y)
        sobel_kernel_x = np.array([
            [1, 0, -1],
            [2, 0, -2],
            [1, 0, -1],
        ])
        sobel_kernel_y = sobel_kernel_x.transpose()
        sobel_x = self._convolution(gray, sobel_kernel_x)
        sobel_y = self._convolution(gray, sobel_kernel_y)

        # расчет ковариационной матрицы градиентов
        sobel_xx = sobel_x * sobel_x
        sobel_yy = sobel_y * sobel_y
        sobel_xy = sobel_x * sobel_y

        # сглаживание шумов
        gauss_kernel = self._gauss_kernel()
        smoothed_xx = self._convolution(sobel_xx, gauss_kernel)
        smoothed_xy = self._convolution(sobel_xy, gauss_kernel)
        smoothed_yy = self._convolution(sobel_yy, gauss_kernel)

        det = smoothed_xx * smoothed_yy - smoothed_xy * smoothed_xy
        trace = smoothed_xx + smoothed_yy
        r = det - 0.05 * (trace ** 2)

        threshold = 0.01
        result_image[np.where(r > threshold * np.max(r))] = [0, 0, 255]
        return result_image

    def corner_detection_cv(self, image: np.ndarray) -> np.ndarray:
        """
        Выполняет обнаружение углов на изображении.

        Использует алгоритм Харриса (cv2.cornerHarris) для поиска углов.
        Углы выделяются красным цветом на копии исходного изображения.

        Args:
            image (np.ndarray): Входное изображение (RGB).

        Returns:
            np.ndarray: Изображение с выделенными углами (красные точки).
        """
        gray = self._rgb_to_grayscale(image)
        gray = np.float32(gray)
        dst = cv2.cornerHarris(gray, 2, 3, 0.04)
        dst = cv2.dilate(dst, None)
        result = image.copy()
        result[dst > 0.01 * dst.max()] = [255, 0, 0]
        return result

    def circle_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Выполняет обнаружение окружностей на изображении.

        Использует преобразование Хафа (cv2.HoughCircles) для поиска окружностей.
        Найденные окружности выделяются зелёным цветом, центры — красным.

        Args:
            image (np.ndarray): Входное изображение (RGB).

        Returns:
            np.ndarray: Изображение с выделенными окружностями.
        """
        raise NotImplementedError("Метод обнаружения окружностей пока не реализован.")
