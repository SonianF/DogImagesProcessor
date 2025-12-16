import functools
import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from .CatImage import CatImage, CatImageRGB
import os
from dotenv import load_dotenv
import numpy as np
import cv2
import time

import asyncio
from asyncio import Queue
import aiohttp
import aiofiles

logger = logging.getLogger(__name__)
class CatImageProcessor:

    @staticmethod
    def time_logger(func):
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            start = time.time()
            logger.debug(f"Начало работы метода {func.__name__}")
            result = func(self, *args, **kwargs)
            end = time.time()
            logger.debug(f"Выполнение метода {func.__name__} завершено за {end - start:.3f} секунд.")
            return result

        return wrapper

    @staticmethod
    def async_time_logger(func):
        @functools.wraps(func)
        async def wrapper(self, *args, **kwargs):
            start = time.time()
            logger.debug(f"Начало работы метода {func.__name__}")
            result = await func(self, *args, **kwargs)
            end = time.time()
            logger.debug(f"Выполнение метода {func.__name__} завершено за {end - start:.3f} секунд.")
            return result

        return wrapper

    def __init__(self):
        load_dotenv()
        # URL запроса для одной случайной картинки кошки, у которой есть порода
        self.__api_url: str = "https://api.thecatapi.com/v1/images/search?has_breeds=1"
        self.__api_key = os.getenv('API_KEY')

    async def fetch_image(self, session, image_id) -> CatImage:
        # Заголовок с API ключом
        headers = {
            "x-api-key": self.__api_key
        }
        if not headers["x-api-key"]:
            raise ValueError("API_KEY не найден в .env файле!")
        try:
            async with session.get(f"{self.__api_url}", headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    logger.debug('Получено тело json-файла')
                    if data:
                        image = data[0]
                        image_url = image['url']
                        breed_info = image.get("breeds", [])
                        breeds_name = breed_info[0]["name"] if breed_info else "Unknown_breed"
                        logger.debug('Информация о фотографии извлечена из json-файла')
                        async with session.get(image_url) as img_response:
                            if img_response.status == 200:
                                image_bytes = await img_response.read()
                                image_array = np.frombuffer(image_bytes, dtype=np.uint8)
                                image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
                                cat_image = CatImageRGB(image_id, image_url, breeds_name, image)
                                logger.debug(f"Фото {image_id} получено")
                                return cat_image
                            else:
                                logger.error(f"Ошибка загрузки изображения: {response.status}")
                                return None
                    else:
                        logger.error("Получен пустой или некорректный ответ от API")
                        return None
                else:
                    logger.error(f"API запрос вернул статус {response.status}")
                    return None
        except aiohttp.ClientError as e:
            logger.error(f"Ошибка сети при запросе изображения {image_id}: {e}")
            return None
        except (ValueError, KeyError, IndexError) as e:
            logger.error(f"Ошибка парсинга данных API для изображения {image_id}: {e}")
            return None
        except Exception as e:
            logger.error(f"Неожиданная ошибка при загрузке изображения {image_id}: {e}")
            return None

    @async_time_logger
    async def fetch_images(self, download_queue_for_processing: Queue,
                           download_queue_for_saving: Queue, limit: int = 1):
        async with aiohttp.ClientSession() as session:
            tasks = []
            for i in range(limit):
                task = asyncio.create_task(self.fetch_image(session, i + 1))
                logger.debug("Задача создана")
                tasks.append(task)

            for coro in asyncio.as_completed(tasks):
                logger.debug("Все задачи запущены методом as_completed")
                result = await coro
                if result is not None and not isinstance(result, Exception):
                    await download_queue_for_processing.put(result)
                    logger.debug("Изображение добавлено в очередь для последующей обработки")
                    await download_queue_for_saving.put(result)
                    logger.debug("Изображение добавлено в очередь для сохранения оригиналов")
            await download_queue_for_processing.put(None)
            logger.debug("Очередь для обработки изображений пуста")
            await download_queue_for_saving.put(None)
            logger.debug("Очередь для сохранения оригиналов пуста")
        # except ConnectionError:
        #     logger.error('Не удалось подключиться к серверу')

    @staticmethod
    @async_time_logger
    async def write_to_files(save_queue: Queue):
        os.makedirs('cat_photos', exist_ok=True)

        while True:
            image = await save_queue.get()
            if image is None:
                logger.debug("Очередь для сохранения пуста")
                break
            logging.debug("Изображение для сохранения получено из очереди")
            processed = f"processed_{image.processing_type}" if image.processed else "original"
            filename = os.path.join('cat_photos', f"{image.image_id}_{image.breed}_{processed}.jpg")
            success, encoded_image = cv2.imencode('.jpg', image.image)
            if success:
                async with aiofiles.open(filename, 'wb') as f:
                    await f.write(encoded_image.tobytes())
                logger.debug(f"Фото {image.image_id} сохранено в {filename}")
            else:
                logger.error("Не удалось записать фото")
            save_queue.task_done()

    @staticmethod
    def process_library(image: CatImage) -> CatImage:
        pid = os.getpid()
        logger.debug(f"[PID {pid}] Начало обработки изображения {image.image_id} с помощью cv2")
        new_image = image.edge_detection_library()
        logger.debug(f"[PID {pid}] Конец обработки изображения {image.image_id} с помощью cv2")
        return new_image

    @staticmethod
    def process_selfmade(image: CatImage) -> CatImage:
        pid = os.getpid()
        logger.debug(f"[PID {pid}] Начало обработки изображения {image.image_id} с помощью самописной функции")
        new_image = image.edge_detection_selfmade()
        logger.debug(f"[PID {pid}] Конец обработки изображения {image.image_id} с помощью самописной функции")
        return new_image

    @staticmethod
    @async_time_logger
    async def process_images(download_queue: Queue,
                             processed_queue: Queue,
                             add_queue: Queue,
                             limit: int):
        loop = asyncio.get_running_loop()
        cpu_count = multiprocessing.cpu_count()

        num_workers = min(max(2, cpu_count - 1), limit)

        workers = []
        for i in range(num_workers):
            worker = asyncio.create_task(
                CatImageProcessor._image_worker(
                    loop, download_queue, processed_queue, add_queue
                )
            )
            workers.append(worker)

        logger.debug(f'Создано {num_workers} задач для обработки изображений')

        await asyncio.gather(*workers)
        logger.debug(f'Все задачи по обработке изображений выполнены')
        await processed_queue.put(None)
        await add_queue.put(None)

    @staticmethod
    async def _image_worker(loop,
                            download_queue: Queue,
                            processed_queue: Queue,
                            add_queue: Queue):

        while True:
            image = await download_queue.get()

            if image is None:
                await download_queue.put(None)
                download_queue.task_done()
                logger.debug("Очередь для обработки пуста")
                break
            pid = os.getpid()
            logger.debug(f'[PID {pid}] Начало обработки изображения {image.image_id}')
            try:
                with ProcessPoolExecutor(max_workers=2) as executor:

                    self_future = loop.run_in_executor(executor, CatImageProcessor.process_selfmade, image)
                    lib_future = loop.run_in_executor(executor, CatImageProcessor.process_library, image)

                    self_result, lib_result = await asyncio.gather(self_future, lib_future, return_exceptions=True)

                    if not isinstance(lib_result, Exception) and lib_result:
                        await processed_queue.put(lib_result)
                        logger.debug(f'Изображение, обработанное библиотекой cv2, добавлено в очередь для записи')
                    if not isinstance(self_result, Exception) and self_result:
                        await processed_queue.put(self_result)
                        logger.debug(f'Изображение, обработанное самописной библиотекой, добавлено в очередь для записи')
                        await add_queue.put((image, self_result))  # складываем только selfmade
                        logger.debug(f'Изображения передены в очередь для сложения')

            except Exception as e:
                logger.error(f"Ошибка обработки: {e}")
            finally:
                logger.debug(f'[PID {pid}] Конец обработки изображения {image.image_id}')
                download_queue.task_done()

    @staticmethod
    @async_time_logger
    async def add_images(add_queue: Queue, save_queue: Queue):
        while True:
            images = await add_queue.get()
            if images is None:
                await save_queue.put(None)
                add_queue.task_done()
                logger.debug(f'Все изображения сохранены, очередь пуста')
                break
            logger.debug(f'Изображнения для выполнения сложения получены')
            logger.debug(f"Начало сложения для изображения {images[0].image_id}")
            first_image, second_image = images
            result = first_image + second_image
            logger.debug(f"Конец сложения для изображения {images[0].image_id}")
            await save_queue.put(result)
            logger.debug(f"Результат сложения изображений добавлен в очередь для сохранения")
            add_queue.task_done()
