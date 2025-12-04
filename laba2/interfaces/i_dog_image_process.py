
from abc import ABC, abstractmethod


import numpy as np


class IDogImageProcess(ABC):
    """
    """
    @abstractmethod
    def API_access(self, path: str, url: str, n: int) -> dict:
        """
        Получение файлов с сайта.

        Args:
            path (str): путь к файлу с API ключом.
            url (str): ссылка на сайт.
            n (int): количество загружаемых фото.
        """
        pass

    @abstractmethod
    def save_image(self, data: dict):
        """
        Сохранение файлов с сайта.

        Args:
            data (dict): словарь значений для изображения.
        """
        pass


def measure_time(method):
    pass


class ProcessorImpl(IDogImageProcess):
    @measure_time
    def API_access(self, path: str, url: str, n: int) -> dict:
        pass

    @measure_time
    def save_image(self, data: dict):
        pass