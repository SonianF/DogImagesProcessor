import interfaces
import requests

from PIL import Image
import requests
import io
import numpy as np
import cv2


class DogImage:
    def __init__(self, image_id: int, url: str, breed: str, image_data: np.array, label: str, method: str = None):
        self._image_id = image_id
        self._url = url
        self._breed = breed
        self._image = image_data
        self._label = label
        self._method = method

    @property
    def id(self):
        return self._image_id

    @id.setter
    def id(self, image_id: int):
        self._image_id = image_id

    @property
    def url(self):
        return self._url

    @url.setter
    def url(self, url: str):
        self._url = url

    @property
    def breed(self):
        return self._breed

    @breed.setter
    def breed(self, breed: str):
        self._breed = breed

    @property
    def label(self):
        return self._label

    @label.setter
    def label(self, label: str):
        self._label = label

    @property
    def image(self):
        return self._image

    @image.setter
    def image(self, image: np.array):
        self._image = image

    @property
    def method(self):
        return self._method

    @method.setter
    def method(self, method: str):
        self._method = method


    @staticmethod
    def convolution(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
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

        pad_height = k_height // 2
        pad_width = k_width // 2

        result_image = np.zeros_like(image, dtype=np.float32)

        if image.ndim == 2:
            channels = 1
            padded_image = np.pad(image, ((pad_height, pad_height), (pad_width, pad_width)), mode='constant',
                                  constant_values=0)
        elif image.ndim == 3:
            channels = image.shape[2]
            padded_image = np.pad(image, ((pad_height, pad_height), (pad_width, pad_width), (0, 0)), mode='constant',
                                  constant_values=0)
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

    @staticmethod
    def rgb_to_grayscale(image: np.ndarray) -> np.ndarray:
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
        gray = weights[0] * blue + weights[1] * green + weights[2] * red
        return gray.astype(np.uint8)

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
        if image.ndim != 3:
            gray = image.copy()
        else:
            gray = self.rgb_to_grayscale(image)

        # создание Гауссового ядра
        kernel = self.gauss_kernel()

        # применение свертки с гауссовым ядром
        convoluted = self.convolution(gray, kernel)

        sobel_kernel_x = np.array([
            [1, 0, -1],
            [2, 0, -2],
            [1, 0, -1],
        ])

        sobel_kernel_y = sobel_kernel_x.transpose()
        sobel_x = self.convolution(convoluted, sobel_kernel_x)
        sobel_y = self.convolution(convoluted, sobel_kernel_y)

        gradient = np.sqrt(np.power(sobel_x, 2) + np.power(sobel_y, 2)).astype(np.float_)

        threshold = 0.15 * gradient.max()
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
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        return edges

    def __add__(self, other):
        """Сложение двух изображений
        """
        if not isinstance(other, DogImage):
            raise ValueError("Можно складывать только с другим объектом DogImage")

        array1 = self.image
        array2 = other.image

        if array1.ndim == 3 and array2.ndim == 2:
            array2 = np.stack([array2] * 3, axis=-1).astype(np.float32)
        elif array1.ndim == 2 and array2.ndim == 3:
            array1 = np.stack([array1] * 3, axis=-1).astype(np.float32)

        result_array = array2 + array1

        result_array = np.clip(result_array, 0, 255).astype(np.uint8)

        return DogImage(
            image_id=self.id,
            url=f"combined_{self.url}",
            breed=f"combined_{self.breed}",
            image_data=result_array,
            label="processed",
            method='sum'
        )

    def __sub__(self, other):
        """Вычитание двух изображений"""

        if not isinstance(other, DogImage):
            raise ValueError("Можно вычитать только с другим объектом DogImage")

        array1 = self.image
        array2 = other.image

        if array1.ndim == 3 and array2.ndim == 2:
            array2 = np.stack([array2] * 3, axis=-1).astype(np.float32)
        elif array1.ndim == 2 and array2.ndim == 3:
            array1 = np.stack([array1] * 3, axis=-1).astype(np.float32)

        result_array = array1 - array2
        result_array = np.clip(result_array, 0, 255).astype(np.uint8)

        return DogImage(
            image_id=self.id,
            url=f"subtracted_{self.url}",
            breed=f"subtracted_{self.breed}",
            image_data=result_array,
            label="processed",
            method='sub'
        )

    def __str__(self):
        return f"DownloadedImage(breed={self._breed}, url={self._url})"

    def __repr__(self):
        return f"DownloadedImage(breed={self._breed}, url={self._url})"