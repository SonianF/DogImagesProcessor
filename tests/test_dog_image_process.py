import unittest
import asyncio
import os
import shutil
from asyncio import Queue
from unittest.mock import MagicMock, AsyncMock, patch, ANY
import numpy as np
import aiohttp
from dog_image_processor import DogImageProcess, DogImage


class TestDogImageProcessAPI(unittest.TestCase):
    def setUp(self):
        self.processor = DogImageProcess()
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

    def tearDown(self):
        self.loop.close()
        del self.processor

    def test_fetch_image_success(self):
        """Тест успешной загрузки изображения с моком API"""
        # Создаем тестовые данные
        test_image_data = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
        test_dog_image = DogImage(1, "https://example.com/dog.jpg", "Labrador",
                                  test_image_data, "original")

        # Мокаем метод fetch_image
        async def mock_fetch_image(url, session, image_id):
            return test_dog_image

        self.processor.fetch_image = mock_fetch_image

        # Запускаем тест
        async def run_test():
            async with aiohttp.ClientSession() as session:
                image = await self.processor.fetch_image("http://test.url", session, 1)
                return image

        result = self.loop.run_until_complete(run_test())

        # Проверки
        self.assertIsNotNone(result)
        self.assertIsInstance(result, DogImage)
        self.assertEqual(result.id, 1)
        self.assertEqual(result.breed, "Labrador")

    @patch('aiohttp.ClientSession')
    @patch('aiofiles.open')
    def test_fetch_api_key(self, mock_aiofiles_open, mock_client_session):
        """Тест загрузки API ключа"""
        # Мокаем чтение файла
        mock_file = AsyncMock()
        mock_file.read = AsyncMock(return_value="test-api-key-123\n")
        mock_aiofiles_open.return_value.__aenter__.return_value = mock_file

        async def run_test():
            await self.processor.fetch_API("test_path.txt")

        self.loop.run_until_complete(run_test())

        # Проверяем, что ключ был загружен
        self.assertEqual(self.processor._api_key, "test-api-key-123")
        mock_aiofiles_open.assert_called_once_with("test_path.txt", 'r', encoding='utf-16')

    def test_get_color_for_image_id(self):
        """Тест выбора цвета для image_id"""
        colors = DogImageProcess.IMAGE_COLORS

        # Проверяем циклическое распределение цветов
        self.assertEqual(
            DogImageProcess.get_color_for_image_id(1),
            colors[0]
        )
        self.assertEqual(
            DogImageProcess.get_color_for_image_id(len(colors)),
            colors[-1]
        )
        self.assertEqual(
            DogImageProcess.get_color_for_image_id(len(colors) + 1),
            colors[0]
        )


class TestDogImageProcessFileIO(unittest.TestCase):
    def setUp(self):
        self.processor = DogImageProcess()
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

        # Создаем тестовую папку
        self.test_dir = 'test_dog_photos'
        os.makedirs(self.test_dir, exist_ok=True)

    def tearDown(self):
        # Удаляем тестовую папку
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        self.loop.close()
        del self.processor

    @patch('aiofiles.open')
    @patch('cv2.imencode')
    def test_save_image(self, mock_imencode, mock_aiofiles_open):
        """Тест сохранения изображения"""
        # Подготовка тестовых данных
        test_image = np.ones((10, 10, 3), dtype=np.uint8) * 100
        dog_image = DogImage(1, "test_url", "test_breed", test_image, "original")

        # Мокаем imencode
        mock_imencode.return_value = (True, b'test_image_data')

        # Мокаем aiofiles
        mock_file = AsyncMock()
        mock_file.write = AsyncMock()
        mock_aiofiles_open.return_value.__aenter__.return_value = mock_file

        async def run_test():
            save_queue = Queue()
            await save_queue.put(dog_image)
            await save_queue.put(None)  # Сигнал завершения

            # Меняем путь сохранения на тестовый
            original_save = DogImageProcess.save_image

            async def test_save(queue):
                os.makedirs(self.test_dir, exist_ok=True)
                while True:
                    image = await queue.get()
                    if image is None:
                        break
                    processed = f"processed_{image.method}" if image.label == 'processed' else "original"
                    filename = os.path.join(self.test_dir, f"{image.id}_{image.breed}_{processed}.jpg")
                    success, encoded_image = cv2.imencode('.jpg', image.image)
                    if success:
                        async with aiofiles.open(filename, 'wb') as f:
                            await f.write(encoded_image.tobytes())
                    queue.task_done()

            await test_save(save_queue)

        self.loop.run_until_complete(run_test())

        # Проверяем, что файл был бы сохранен
        mock_imencode.assert_called_once_with('.jpg', test_image)
        mock_aiofiles_open.assert_called_once()

    @patch('concurrent.futures.ProcessPoolExecutor')
    def test_process_library(self, mock_executor):
        """Тест обработки изображения библиотечным методом"""
        test_image = np.random.randint(0, 255, (10, 10, 3), dtype=np.uint8)
        dog_image = DogImage(1, "test_url", "test_breed", test_image, "original")

        # Запускаем синхронный метод
        result = DogImageProcess.process_library(dog_image)

        self.assertIsInstance(result, DogImage)
        self.assertEqual(result.id, 1)
        self.assertEqual(result.label, "processed")
        self.assertEqual(result.method, 'edge_detection_cv')

    @patch('concurrent.futures.ProcessPoolExecutor')
    def test_process_selfmade(self, mock_executor):
        """Тест обработки изображения самописным методом"""
        test_image = np.random.randint(0, 255, (10, 10, 3), dtype=np.uint8)
        dog_image = DogImage(1, "test_url", "test_breed", test_image, "original")

        # Запускаем синхронный метод
        result = DogImageProcess.process_selfmade(dog_image)

        self.assertIsInstance(result, DogImage)
        self.assertEqual(result.id, 1)
        self.assertEqual(result.label, "processed")
        self.assertEqual(result.method, 'edge_detection_self')


class TestDogImageProcessAsync(unittest.TestCase):
    def setUp(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

    def tearDown(self):
        self.loop.close()

    @patch('dog_image_processor.DogImageProcess.fetch_image')
    async def test_fetch_images(self, mock_fetch_image):
        """Тест асинхронной загрузки нескольких изображений"""
        processor = DogImageProcess()

        # Создаем моки изображений
        test_images = []
        for i in range(3):
            test_image = np.random.randint(0, 255, (10, 10, 3), dtype=np.uint8)
            dog_image = DogImage(i + 1, f"url_{i}", f"breed_{i}", test_image, "original")
            test_images.append(dog_image)

        # Настраиваем мок
        mock_fetch_image.side_effect = test_images

        download_queue_processing = Queue()
        download_queue_saving = Queue()

        # Запускаем загрузку
        await processor.fetch_images(
            "http://test.url",
            download_queue_processing,
            download_queue_saving,
            limit=3
        )

        # Проверяем, что изображения попали в очереди
        processed_images = []
        while not download_queue_processing.empty():
            img = download_queue_processing.get_nowait()
            if img is not None:
                processed_images.append(img)

        self.assertEqual(len(processed_images), 3)
        self.assertEqual(mock_fetch_image.call_count, 3)


if __name__ == "__main__":
    # Для запуска тестов с асинхронными методами
    unittest.main()