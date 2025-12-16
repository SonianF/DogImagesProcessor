"""
Модуль dog_image_processor.py

"""

import interfaces
import string
import os

import numpy as np
import requests
import time
from functools import wraps
from .dog_image import DogImage
from colorama import Fore, Style  # для цветного текста

def measure_time(method):
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        start = time.perf_counter()
        print(Fore.CYAN + f"[{method.__name__}] Начало работы..." + Style.RESET_ALL)
        result = method(self, *args, **kwargs)
        end = time.perf_counter()
        print(Fore.CYAN + f"Время выполнения метода {method.__name__}: {end - start:.4f} секунд" + Style.RESET_ALL)
        return result

    return wrapper


class DogImageProcess:
    IMAGE_COLORS = [
        Fore.GREEN,
        Fore.YELLOW,
        Fore.BLUE,
        Fore.LIGHTRED_EX
    ]

    @staticmethod
    def get_color_for_image_id(image_id: int) -> str:
        """Возвращает цвет для конкретного image_id"""
        # Используем остаток от деления для выбора цвета
        color_index = (image_id - 1) % len(DogImageProcess.IMAGE_COLORS)
        return DogImageProcess.IMAGE_COLORS[color_index]


    def __init__(self, dogs=None):
        self.dogs = dogs if dogs is not None else []

    @measure_time
    def API_access(self, path: str, url: str, n: int) -> dict:
        """
        Выполняет запрос к серверу.
        Args:
            path (str): путь к файлу с API-ключом.
            url (str): адрес сайта.
            n (int): количество изображений, которые хотим получить за один запрос.

        Returns:
            dict: тело ответа сервера на запрос.
        """
        file = open(path, "r", encoding='utf-16')
        API_KEY = file.read().strip()
        headers = {"x-api-key": API_KEY}
        params = {"limit": n}

        response = requests.get(url, params=params, headers=headers)
        if response.status_code == 200:
            data = response.json()
        else:
            data = []
            print(f"Ошибка запроса к API: {response.status_code}")
        return data

    @measure_time
    def download_image(self, data: list) -> list:
        """
        Загрузка изображения с сервера.
        Args:
            data (list): список с информацией о каждом изображении, полученный с сервера.
        Returns:
            list: список объектов класса DogImage.
        """
        dogs = []
        if data:
            for i, image_data in enumerate(data, start=1):
                image_url = image_data["url"]
                breed_info = image_data.get("breeds", [])
                breed_name = breed_info[0]["name"] if breed_info else "Unknown_breed"

                img_response = requests.get(image_url)
                if img_response.status_code == 200:
                    try:
                        self.save_image(breed_name, i, img_response.content)
                        # Создаем DogImage только при успешном скачивании
                        dog = DogImage(url=image_url, breed=breed_name, image_data=img_response.content)
                        dogs.append(dog)
                    except Exception as e:
                        print(f"Ошибка при сохранении изображения {i}: {e}")
                else:
                    print(f"Ошибка при скачивании изображения {i}, статус: {img_response.status_code}")
        else:
            print("Изображения не найдены.")
        return dogs

    @measure_time
    def save_image(self, name: str, i: int, content: bytes, word: str = 'original'):
        """
        Сохраняет изображение с заданными параметрами в названии.

        Args:
            name (str): название породы собаки.
            i (int): порядковый номер изображения.
            content (bytes): содержание изображения в байтовом формате.
            word (str): слово, отражающее состояние изображения.
        """
        directory = 'combined_images'
        if word == 'original':
            directory = 'original_images'
        elif word == 'processed':
            directory = 'processed_images'

        if not os.path.exists(directory):
            os.makedirs(directory)

        filename = f"{i}_{name.replace(' ', '_').lower()}_{word}.jpg"
        filepath = os.path.join(directory, filename)

        with open(filepath, "wb") as f:
            f.write(content)
        print(f"Изображение сохранено как {filename}")

    @measure_time
    def process_image(self, operation_name: str) -> list:
        """
        Выполняет обработку изображения разными методами.
        Args:
            operation_name (str): название метода обработки изображения.
        Returns:
            list: список обработанных изображений в виде объектов класса DogImage
        """
        result = []
        if not self.dogs:
            print("Нет изображений для обработки")
            return result

        for i, dog in enumerate(self.dogs, start=1):
            try:
                image_data = dog.image_array

                if hasattr(dog, operation_name) and callable(getattr(dog, operation_name)):
                    operation_method = getattr(dog, operation_name)
                    processed_image_array = operation_method(image=image_data)

                    # Сохраняем обработанное изображение
                    processed_image_bytes = DogImage.convert_array_to_bytes(processed_image_array)
                    self.save_image(dog.breed, i, processed_image_bytes, 'processed')

                    processed_dog = DogImage(
                        url=f"{dog._url}_processed",
                        breed=f"{dog.breed}_processed",
                        image_data=processed_image_bytes
                    )
                    processed_dog.breed="AAAA"
                    print(processed_dog)
                    result.append(processed_dog)
                else:
                    print(f"Метод {operation_name} не найден для изображения {i}")
                    result.append(dog)

            except Exception as e:
                print(f"Ошибка при обработке изображения {i}: {e}")
                result.append(dog)
        return result

    def sum_and_sub_operations(self, downloaded_images, processed_images):
        if downloaded_images and processed_images:
            try:
                for i in range(len(downloaded_images)):
                    original_dog = downloaded_images[i]
                    processed_dog = processed_images[i]

                    result_sum = original_dog + processed_dog

                    result_sub = original_dog - processed_dog

                    self.save_image(
                        f"sum_{original_dog.breed}",
                        i,
                        result_sum.image,
                        'combined'
                    )
                    self.save_image(
                        f"sub_{original_dog.breed}",
                        i,
                        result_sub.image,
                        'combined'
                    )

                print("Операции сложения и вычитания выполнены успешно!")

            except Exception as e:
                print(f"Ошибка при выполнении операций: {e}")
        else:
            print("Недостаточно изображений для выполнения операций")