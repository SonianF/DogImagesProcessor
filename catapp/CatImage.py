from abc import ABC, abstractmethod

import cv2
import numpy as np


class CatImage(ABC):
    def __init__(self, image_id: int, url: str, breed: str, image: np.ndarray, processed: bool = False,
                 processing_type: str = None):
        self.__image_id = image_id
        self.__url = url
        self.__breed = breed
        self.__image = image
        self.__processed = processed
        self.__processing_type = processing_type  # самописной или библиотечной функцией

    @property
    def image_id(self):
        return self.__image_id

    @property
    def breed(self):
        return self.__breed

    @property
    def image(self):
        return self.__image

    @property
    def url(self):
        return self.__url

    @property
    def processed(self):
        return self.__processed

    @property
    def processing_type(self):
        return self.__processing_type

    @processing_type.setter
    def processing_type(self, value: str):
        assert value in ("selfmade", "library", "addition", "subtraction")
        self.__processing_type = value

    @staticmethod
    def _convolution(image: np.ndarray, kernel: np.ndarray) \
            -> np.ndarray:
        """
        Выполняет свёртку изображения с заданным ядром.

        В методе используются векторные операции numpy.
        В цикле по элементам ядра создается срез изображения со сдвигом,
        соответствующим позиции элемента ядра,
        и срез умножается на соответствующее значение элемента ядра.

        Args:
            image (np.ndarray): Входное изображение (чёрно-белое).
            kernel (np.ndarray): Ядро свёртки (матрица).

        Returns:
            np.ndarray: Изображение после применения свёртки.
        """
        # Размеры изображения и ядра
        i_height, i_width = image.shape[:2]
        # предполагается, что ядро квадратное
        k_height, k_width = kernel.shape

        # Паддинг (отступ) для сохранения размера
        pad_h = k_height // 2
        pad_w = k_width // 2

        result = np.zeros_like(image, dtype=np.float32)

        if image.ndim == 2:  # ч/б изображение
            channels = 1
            padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)),
                                  mode='constant', constant_values=0)
        else:  # цветное изображение
            channels = image.shape[2]
            padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)),
                                  mode='constant', constant_values=0)

        # цикл проходит по элементам ядра
        for k_row in range(k_height):
            for k_col in range(k_width):
                # срез изображения, соответствующий элементу ядра
                region = padded_image[
                         k_row:k_row + i_height,
                         k_col:k_col + i_width,
                         ]
                result += kernel[k_row, k_col] * region

        return result

    @staticmethod
    @abstractmethod
    def _rgb_to_grayscale_selfmade(image: np.ndarray) -> np.ndarray:
        """
        Преобразует RGB-изображение в оттенки серого.

        Вычисляет взвешенную сумму значений R, G, B каналов изображения,
        получая одноканальное изображение в оттенках серого.

        Args:
            image (np.ndarray): Входное RGB-изображение.

        Returns:
            np.ndarray: Одноканальное изображение в оттенках серого.
        """

    @staticmethod
    def _gauss_kernel(sigma: float = 1) -> np.ndarray:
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

    @staticmethod
    def _double_threshold(gradient: np.ndarray) -> np.ndarray:
        """
        Двойной порог - часть алгоритма выделения краев.
        Выделяет сильные и слабые границы изображения и придает им
        соответствующие значения
        Args:
            gradient (np.ndarray): матрица вычисленного градиента
        Returns:
            np.ndarray: Изображение с результатом выделения границ
        """
        low_threshold = 50
        high_threshold = 150

        # Создаем пустое изображение результата после двойного порога
        result = np.zeros_like(gradient, dtype=np.uint8)

        strong_value = 255
        weak_value = 150

        # Помечаем сильные границы
        strong_i, strong_j = np.where(gradient >= high_threshold)
        result[strong_i, strong_j] = strong_value

        # Помечаем слабые границы
        weak_i, weak_j = np.where((gradient >= low_threshold) &
                                  (gradient < high_threshold))
        result[weak_i, weak_j] = weak_value

        return result

    @staticmethod
    def _sobel_filter(image: np.ndarray) \
            -> tuple[np.ndarray, np.ndarray]:
        """
        Применяет фильтры Собеля для вычисления
        градиентов изображения по осям X и Y.

        Args:
            image (np.ndarray): Входное изображение в оттенках серого.

        Returns:
            tuple[np.ndarray, np.ndarray]:
                Кортеж из двух массивов с градиентами по X и по Y соответственно.
        """
        sobel_kernel_x = np.array([
            [1, 0, -1],
            [2, 0, -2],
            [1, 0, -1],
        ])
        sobel_kernel_y = sobel_kernel_x.transpose()
        sobel_x = CatImage._convolution(image, sobel_kernel_x)
        sobel_y = CatImage._convolution(image, sobel_kernel_y)
        return sobel_x, sobel_y

    def edge_detection_selfmade(self) -> "CatImage":
        """
        Выполняет обнаружение границ на изображении.

        Returns:
            np.ndarray: Одноканальное изображение с выделенными границами.
        """
        image = self.image

        gray = self._rgb_to_grayscale_selfmade(image)

        # создание Гауссового ядра
        kernel = CatImage._gauss_kernel()

        # применение свертки с гауссовым ядром
        convoluted = CatImage._convolution(gray, kernel)

        # фильтр собеля (расчет градиентов по X и Y)
        sobel_x, sobel_y = CatImage._sobel_filter(convoluted)

        # получение значения градиента
        gradient = np.sqrt(np.power(sobel_x, 2) + np.power(sobel_y, 2))

        # Двойной порог
        result = CatImage._double_threshold(gradient)

        return CatImageGray(self.image_id, self.url, self.breed, result, processed=True, processing_type="selfmade")

    @staticmethod
    @abstractmethod
    def _rgb_to_grayscale_library(image: np.ndarray) -> np.ndarray:
        """
        Преобразует RGB-изображение в оттенки серого.

        Использует функцию cv2.cvtColor для преобразования цветного изображения
        в чёрно-белое.

        Args:
            image (np.ndarray): Входное RGB-изображение.

        Returns:
            np.ndarray: Одноканальное изображение в оттенках серого.
        """
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    def edge_detection_library(self) -> "CatImage":
        """
        Выполняет обнаружение границ на изображении.

        Использует оператор Кэнни (cv2.Canny) для выделения границ.
        Предварительно изображение преобразуется в оттенки серого.

        Returns:
            np.ndarray: Одноканальное изображение с выделенными границами.
        """
        gray = CatImage._rgb_to_grayscale_library(self.image)
        edges = cv2.Canny(gray, 100, 200)
        return CatImageGray(self.image_id, self.url, self.breed, edges, processed=True, processing_type="library")

    # Функция для паддинга массива до желаемого размера
    @staticmethod
    def _pad_to_shape(img, target_h, target_w):
        h, w = img.shape[:2]
        pad_bottom = target_h - h
        pad_right = target_w - w

        # Формируем параметры паддинга для numpy.pad
        if img.ndim == 3:  # Цветное изображение
            pad_width = ((0, pad_bottom), (0, pad_right), (0, 0))
        else:  # Ч/б изображение
            pad_width = ((0, pad_bottom), (0, pad_right))

        # Паддинг нулями
        return np.pad(img, pad_width, mode='constant', constant_values=0)

    @abstractmethod
    def _to_rgb(self, image: np.ndarray) -> np.ndarray:
        """Преобразует изображение к цветному формату (3 канала)."""

    def __add__(self, other):
        if not isinstance(other, CatImage):
            return NotImplemented

        both_gray = isinstance(self, CatImageGray) and isinstance(other, CatImageGray)
        if both_gray:
            img1 = self.image
            img2 = other.image
        else:  # если хотя бы одно изображение цветное, приводим оба к цветным
            img1 = self._to_rgb(self.__image)
            img2 = other._to_rgb(other.image)

        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # Вычисляем размеры итогового изображения
        new_h = max(h1, h2)
        new_w = max(w1, w2)

        img1_padded = self._pad_to_shape(img1, new_h, new_w)
        img2_padded = self._pad_to_shape(img2, new_h, new_w)

        # Складываем изображения, приводи к uint16, чтобы избежать переполнения,
        # потом обратно к uint8 с обрезанием значений
        result_img = (np.clip(img1_padded.astype(np.uint16) + img2_padded.astype(np.uint16),
                              0, 255).astype(np.uint8))
        new_id = self.image_id  # плохое, но простое решение
        new_url = self.url if self.url == other.url else 'None'
        new_breed = self.breed if self.breed == other.breed else f"{self.breed}_{other.breed}"
        return self.__class__(new_id, new_url, new_breed,
                              result_img,
                              processed=True,
                              processing_type="addition")

    def __sub__(self, other):
        if not isinstance(other, CatImage):
            return NotImplemented

        minus_other = other.__class__(other.image_id, other.url, other.breed, other.image.astype(np.int8) * (-1))
        result = self + minus_other
        result.processing_type = "subtraction"
        return result

    def __str__(self):
        return (
            f"Image of a {self.breed} cat.\n"
            f"ID: {self.image_id}\n"
            f"Size: {self.image.shape[:2]}\n"
            f"Mode: {'RGB' if self.image.ndim == 3 else 'Gray'}\n"
            f"Was processed: {self.processed} {'by ' + self.processing_type if self.processed else ''}"
        )


class CatImageRGB(CatImage):
    @staticmethod
    def _rgb_to_grayscale_library(image: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    @staticmethod
    def _rgb_to_grayscale_selfmade(image: np.ndarray) -> np.ndarray:
        # Разделение на каналы B, G, R
        blue = image[:, :, 0]
        green = image[:, :, 1]
        red = image[:, :, 2]

        # стандартные веса RGB каналов для преобразования в ч/б
        weights = [0.2989, 0.5870, 0.1140]
        gray = weights[0] * red + weights[1] * green + weights[2] * blue

        return gray.astype(np.uint8)

    def _to_rgb(self, image: np.ndarray) -> np.ndarray:
        return image.copy()  # уже цветное


class CatImageGray(CatImage):
    @staticmethod
    def _rgb_to_grayscale_library(image: np.ndarray) -> np.ndarray:
        return image.copy()

    @staticmethod
    def _rgb_to_grayscale_selfmade(image: np.ndarray) -> np.ndarray:
        return image.copy()

    def _to_rgb(self, image: np.ndarray) -> np.ndarray:
        return np.stack([image] * 3, axis=-1)  # повтор по каналам
