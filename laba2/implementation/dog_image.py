import interfaces
import requests

from PIL import Image
import requests
import io
import numpy as np
import cv2


class DogImage:
    def __init__(self, url: str, breed: str, image_data: bytes):
        self._url = url
        self._breed = breed
        self._image = image_data
        self._image_array = None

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
    def image(self):
        return self._image

    @property
    def image_array(self):
        """Ленивая загрузка массива изображения"""
        if self._image_array is None:
            self._image_array = self.convert_bytes_to_array(self._image)
        return self._image_array

    @staticmethod
    def convert_bytes_to_array(image_bytes: bytes) -> np.ndarray:
        """
        Выполняет преобразование потока байтов в np.array.

        Args:
            image_bytes (bytes): Входное байтовое изображение.

        Returns:
            np.ndarray: Изображение в формате массива.
        """
        image = Image.open(io.BytesIO(image_bytes))
        return np.array(image)

    @staticmethod
    def convert_array_to_bytes(image_array: np.ndarray, format='jpeg') -> bytes:
        """
        Выполняет преобразование np.array в поток байтов.

        Args:
            image_array (np.ndarray): Входное изображение в формате np.ndarray.
            format: формат файла изображения.

        Returns:
            bytes: Выходное байтовое изображение.
        """
        image = Image.fromarray(image_array)
        with io.BytesIO() as output:
            image.save(output, format=format)
            return output.getvalue()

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

        array1 = self.image_array
        array2 = other.image_array

        if array1.ndim == 3 and array2.ndim == 2:
            array2 = np.stack([array2] * 3, axis=-1).astype(np.float32)
        elif array1.ndim == 2 and array2.ndim == 3:
            array1 = np.stack([array1] * 3, axis=-1).astype(np.float32)

        result_array = array2 + array1

        result_array = np.clip(result_array, 0, 255).astype(np.uint8)

        result_bytes = self.convert_array_to_bytes(result_array)
        return DogImage(
            url=f"combined_{self._url}",
            breed=f"combined_{self._breed}",
            image_data=result_bytes
        )

    def __sub__(self, other):
        """Вычитание двух изображений"""

        if not isinstance(other, DogImage):
            raise ValueError("Можно вычитать только с другим объектом DogImage")

        array1 = self.image_array
        array2 = other.image_array

        if array1.ndim == 3 and array2.ndim == 2:
            array2 = np.stack([array2] * 3, axis=-1).astype(np.float32)
        elif array1.ndim == 2 and array2.ndim == 3:
            array1 = np.stack([array1] * 3, axis=-1).astype(np.float32)

        result_array = array1 - array2
        result_array = np.clip(result_array, 0, 255).astype(np.uint8)

        result_bytes = self.convert_array_to_bytes(result_array)
        return DogImage(
            url=f"subtracted_{self._url}",
            breed=f"subtracted_{self._breed}",
            image_data=result_bytes
        )

    def __str__(self):
        return f"DownloadedImage(breed={self._breed}, url={self._url})"

    def __repr__(self):
        return f"DownloadedImage(breed={self._breed}, url={self._url})"