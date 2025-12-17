"""
Модуль dog_image_processor.py

"""
import asyncio
import multiprocessing
from asyncio import Queue
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import interfaces
import string
import os
import logging

import numpy as np
import requests
import time
from functools import wraps
from .dog_image import DogImage
from colorama import Fore, Style  # для цветного текста

import aiofiles
import aiohttp
from aiohttp import ClientSession
logger = logging.getLogger(__name__)
def measure_time(method):
    @wraps(method)
    async def async_wrapper(self, *args, **kwargs):
        start = time.perf_counter()
        print(Fore.CYAN + f"[{method.__name__}] Начало работы..." + Style.RESET_ALL)
        result = await method(self, *args, **kwargs)
        end = time.perf_counter()
        print(f"Время выполнения метода {method.__name__}: {end - start:.4f} секунд")
        return result

    @wraps(method)
    def sync_wrapper(self, *args, **kwargs):
        start = time.perf_counter()
        print(Fore.CYAN + f"[{method.__name__}] Начало работы..." + Style.RESET_ALL)
        result = method(self, *args, **kwargs)
        end = time.perf_counter()
        print(Fore.CYAN + f"Время выполнения метода {method.__name__}: {end - start:.4f} секунд" + Style.RESET_ALL)
        return result

    if asyncio.iscoroutinefunction(method):
        return async_wrapper
    else:
        return sync_wrapper

class DogImageProcess:
    IMAGE_COLORS = [
        Fore.GREEN,
        Fore.YELLOW,
        Fore.BLUE,
        Fore.LIGHTRED_EX
    ]

    def __init__(self):
        self._api_key = None

    async def fetch_API(self, path):
        if self._api_key is None:
            async with aiofiles.open(path, 'r', encoding='utf-16') as f:
                self._api_key = (await f.read()).strip()

    @staticmethod
    def get_color_for_image_id(image_id: int) -> str:
        """Возвращает цвет для конкретного image_id"""
        # Используем остаток от деления для выбора цвета
        color_index = (image_id - 1) % len(DogImageProcess.IMAGE_COLORS)
        return DogImageProcess.IMAGE_COLORS[color_index]

    @measure_time
    async def fetch_image(self, url, session, image_id):
        headers = {"x-api-key": self._api_key}

        async with session.get(url=url, headers=headers)as response:
            if response.status == 200:
                data = await response.json()
                if data:
                    image = data[0]
                    image_url = image["url"]
                    breed_info = image.get("breeds", [])
                    breed_name = breed_info[0]["name"] if breed_info else "Unknown_breed"
                    # Скачиваем и записываем файл (асинхронно)
                    async with session.get(image_url) as img_response:
                        if img_response.status == 200:
                            image_bytes = await img_response.read()
                            image_array = np.frombuffer(image_bytes, dtype=np.uint8)
                            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
                            if image is None:
                                print("Не удалось декодировать изображение: повреждённые или некорректные данные")
                                return None
                            dog_image = DogImage(image_id, image_url, breed_name, image, label="original")
                            color = self.get_color_for_image_id(image_id)
                            print(color + f"Фото {image_id} получено:" + Style.RESET_ALL)
                            print(color + str(dog_image) + Style.RESET_ALL)
                            return dog_image
                        else:
                            print("Ошибка загрузки изображения:", response.status)
                else:
                    print("Данные не получены")
            else:
                print("Ошибка запроса:", response.status)
        return None

    @measure_time
    async def fetch_images(self, url, download_queue_for_processing: Queue,
                           download_queue_for_saving: Queue, limit: int = 1):
        async with aiohttp.ClientSession() as session:
            tasks = []
            for i in range(limit):
                task = self.fetch_image(url, session, i + 1)
                tasks.append(task)

            a = asyncio.as_completed(tasks) #здесь выполняется итератор корутин (возвращаются future-объекты)
            for coro in a:
                result = await coro
                if result is not None and not isinstance(result, Exception):
                    await download_queue_for_processing.put(result)  # Кладем в очередь для обработки
                    await download_queue_for_saving.put(result)  # очередь для сохранения оригиналов
                # Сигнал о завершении скачивания
            await download_queue_for_processing.put(None)
            await download_queue_for_saving.put(None)

    @staticmethod
    @measure_time
    async def save_image(save_queue: Queue):
        # Создаем папку, если она не существует
        os.makedirs('dog_photos', exist_ok=True)

        while True:
            image = await save_queue.get()
            if image is None:
                break
            processed = f"processed_{image.method}" if image.label == 'processed' else "original"
            filename = os.path.join('dog_photos', f"{image.id}_{image.breed}_{processed}.jpg")
            success, encoded_image = cv2.imencode('.jpg', image.image)
            if success:
                async with aiofiles.open(filename, 'wb') as f:
                    await f.write(encoded_image.tobytes())
                color = DogImageProcess.get_color_for_image_id(image.id)
                print(color + f"Фото {image.id} сохранено в {filename}" + Style.RESET_ALL)
            save_queue.task_done()

    @staticmethod
    def process_library(image: DogImage):

        pid = os.getpid()
        color = DogImageProcess.get_color_for_image_id(image.id)
        print(
            color +
            f"[PID {pid}] Начало обработки изображения {image.id} с помощью cv2"
            + Style.RESET_ALL)
        result_image = DogImage(
            image_id=image.id,
            url=image.url,
            breed=image.breed,
            image_data=image.edge_detection_cv(image.image),
            label="processed",
            method='edge_detection_cv'
        )
        print(
            color +
            f"[PID {pid}] Конец обработки изображения {image.id} с помощью cv2"
            + Style.RESET_ALL)
        return result_image

    @staticmethod
    def process_selfmade(image: DogImage):
        pid = os.getpid()
        color = DogImageProcess.get_color_for_image_id(image.id)
        print(
            color +
            f"[PID {pid}] Начало обработки изображения {image.id} с помощью самописной функции"
            + Style.RESET_ALL)
        result_image = DogImage(
            image_id=image.id,
            url=image.url,
            breed=image.breed,
            image_data=image.edge_detection(image.image),
            label="processed",
            method='edge_detection_self'
        )
        print(
            color +
            f"[PID {pid}] Конец обработки изображения {image.id} с помощью самописной функции"
            + Style.RESET_ALL)
        return result_image

    @staticmethod
    @measure_time
    async def process_images(download_queue: Queue,
                             processed_queue: Queue,
                             add_queue: Queue, limit):
        loop = asyncio.get_running_loop()
        cpu_count = multiprocessing.cpu_count()

        # Количество воркеров для обработки изображений
        num_workers = min(max(2, cpu_count - 1), limit)

        # Создаем задачи
        workers = []
        for i in range(num_workers):
            worker = asyncio.create_task(
                DogImageProcess._image_worker(
                    loop, download_queue, processed_queue, add_queue
                )
            )
            workers.append(worker)

        # Ждем завершения всех задач
        await asyncio.gather(*workers)

        # Сигнализируем о завершении
        await processed_queue.put(None)
        await add_queue.put(None)

    @staticmethod
    async def _image_worker(loop,
                            download_queue: Queue,
                            processed_queue: Queue,
                            add_queue: Queue):

        while True:
            image = await download_queue.get()  # получаем изображение из очереди

            if image is None:  # Сигнал о завершении
                await download_queue.put(None)
                download_queue.task_done()
                break
            color = DogImageProcess.get_color_for_image_id(image.id)
            pid = os.getpid()
            print(color + f'[PID {pid}] Начало обработки изображения {image.id}' + Style.RESET_ALL)
            try:
                with ProcessPoolExecutor(max_workers=2) as executor:

                    self_future = loop.run_in_executor(executor, DogImageProcess.process_selfmade, image)
                    lib_future = loop.run_in_executor(executor, DogImageProcess.process_library, image)

                    # Ждем multiprocessing результаты
                    self_result, lib_result = await asyncio.gather(self_future, lib_future, return_exceptions=True)

                    if not isinstance(lib_result, Exception) and lib_result:
                        await processed_queue.put(lib_result)
                    if not isinstance(self_result, Exception) and self_result:
                        await processed_queue.put(self_result)
                        await add_queue.put((image, self_result))  # складываем только selfmade

            except Exception as e:
                print(Fore.RED + f"Ошибка обработки: {e}" + Style.RESET_ALL)
            finally:
                print(color + f'[PID {pid}] Конец обработки изображения {image.id}' + Style.RESET_ALL)
                download_queue.task_done()


    @staticmethod
    @measure_time
    async def add_images(add_queue: Queue, save_queue: Queue):
        while True:
            images = await add_queue.get()  # получаем изображение из очереди
            if images is None:  # Сигнал о завершении
                await save_queue.put(None)
                add_queue.task_done()
                break
            color = DogImageProcess.get_color_for_image_id(images[0].id)
            print(color + f"Начало сложения для изображения {images[0].id}" + Style.RESET_ALL)
            first_image, second_image = images
            result = first_image + second_image
            print(color + f"Конец сложения для изображения {images[0].id}" + Style.RESET_ALL)
            await save_queue.put(result)
            add_queue.task_done()
