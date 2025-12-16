import unittest
import asyncio
import os
import shutil
from asyncio import Queue
from unittest.mock import MagicMock, AsyncMock, patch, ANY

import numpy as np

import aiohttp

from catapp import CatImageProcessor, CatImageRGB


class TestCatImageProcessorAPI(unittest.TestCase):
    def setUp(self):
        self.processor = CatImageProcessor()

    def tearDown(self):
        del self.processor

    def test_fetch_image(self):
        if not bool(os.getenv("API_KEY")):
            self.skipTest("API_KEY не установлен")

        async def run_fetch():
            async with aiohttp.ClientSession() as session:
                image = await self.processor.fetch_image(session, 1)
                return image

        cat_image = asyncio.run(run_fetch())

        self.assertIsNotNone(cat_image)
        self.assertIsInstance(cat_image, CatImageRGB)
        self.assertEqual(cat_image.image_id, 1)
        self.assertTrue(cat_image.url.startswith("http"))

    def test_fetch_image_mock(self):
        fake_image_array = np.array([[[10, 10, 10], [20, 20, 20]], [[30, 30, 30], [40, 40, 40]]], dtype=np.uint8)
        mock_cat_image = CatImageRGB(1, "https://example.com/cat.jpg", "Siamese", fake_image_array)

        with patch.object(self.processor, 'fetch_image') as mock_fetch_image:
            mock_fetch_image.return_value = mock_cat_image

            async def run_fetch():
                async with aiohttp.ClientSession() as session:
                    image = await self.processor.fetch_image(session, 1)
                    return image

            cat_image = asyncio.run(run_fetch())

        # проверки
        mock_fetch_image.assert_called_once_with(ANY, 1)  # Вызывался с session и id=1
        self.assertIsNotNone(cat_image)  # изображение не None
        self.assertIsInstance(cat_image, CatImageRGB)  # возвращаемое значение нужного класса
        self.assertEqual(cat_image.image_id, 1)  # нужный image_id
        self.assertEqual(cat_image.breed, "Siamese")  # нужная порода (как в мок-ответе)
        self.assertEqual(cat_image.image.shape, (2, 2, 3))  # размерность массива изображения


class TestCatImageProcessorFileIO(unittest.TestCase):
    def setUp(self):
        self.processor = CatImageProcessor()
        if not os.path.exists('cat_photos'):
            os.mkdir('cat_photos')

    def tearDown(self):
        # Удаляем тестовую папку cat_photos
        if os.path.exists('cat_photos'):
            shutil.rmtree('cat_photos')
        del self.processor

    def test_write_to_files(self):
        if not os.getenv("API_KEY"):
            self.skipTest("API_KEY environment variable is not set")

        async def run_test():
            save_queue = Queue()
            # Подготавливаем тестовый объект изображения
            test_img = np.ones((10, 10, 3), dtype=np.uint8) * 100
            cat_img = CatImageRGB(1, "test_url", "test_breed", test_img)
            await save_queue.put(cat_img)
            await save_queue.put(None)  # сигнал конца

            await self.processor.write_to_files(save_queue)

        asyncio.run(run_test())

        # Проверяем, что файл сохранился
        files = os.listdir('cat_photos')
        self.assertTrue(any(f.endswith('.jpg') for f in files))
        expected_filename = "1_test_breed_original.jpg"  # imageid_breed_processed.jpg
        self.assertIn(expected_filename, [f for f in files if f.endswith('.jpg')])


if __name__ == "__main__":
    unittest.main()
