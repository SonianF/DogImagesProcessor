import unittest
import numpy as np
import cv2
from dog_image_processor import DogImage


class TestDogImage(unittest.TestCase):
    def setUp(self):
        # Подготовка тестового RGB-изображения (3х3 пикселя с 3 каналами)
        self.rgb_image = np.array(
            [
                [[10, 20, 30], [40, 50, 60], [70, 80, 90]],
                [[15, 25, 35], [45, 55, 65], [75, 85, 95]],
                [[20, 30, 40], [50, 60, 70], [80, 90, 250]]
            ],
            dtype=np.uint8
        )

        # Подготовка тестового grayscale изображения (3х3 пикселя)
        self.gray_image = np.array(
            [[10, 20, 30],
             [40, 50, 60],
             [70, 80, 90]],
            dtype=np.uint8
        )

        self.dog_image_rgb = DogImage(1, "http://url", "breed", self.rgb_image, "original")
        self.dog_image_gray = DogImage(2, "http://url_gray", "breed_gray", self.gray_image, "original")

    def tearDown(self):
        del self.rgb_image
        del self.gray_image
        del self.dog_image_rgb
        del self.dog_image_gray

    def test_rgb_to_grayscale(self):
        # Проверка преобразования RGB в grayscale
        grayscale = DogImage.rgb_to_grayscale(self.rgb_image)

        # Проверяем, что результат 2D массив
        self.assertEqual(grayscale.ndim, 2)
        self.assertEqual(grayscale.shape, self.rgb_image.shape[:2])

        # Проверяем примерное значение пикселя (ручной расчет для (0,0))
        # Формула: 0.2989 * R + 0.5870 * G + 0.1140 * B
        expected_pixel_00 = int(0.2989 * 30 + 0.5870 * 20 + 0.1140 * 10)
        self.assertAlmostEqual(grayscale[0, 0].item(), expected_pixel_00, delta=1)

    def test_addition_rgb_rgb(self):
        # Сложение двух RGB изображений
        same_size_image = np.ones(self.rgb_image.shape, dtype=np.uint8) * 10
        other_dog_image = DogImage(2, "http://url2", "breed2", same_size_image, "original")

        result_image = self.dog_image_rgb + other_dog_image

        # Размер результата должен совпадать с входным
        self.assertEqual(result_image.image.shape, self.rgb_image.shape)

        # Проверяем все пиксели: сумма исходных + 10, с ограничением 255
        expected_image = np.clip(self.rgb_image.astype(np.uint16) + 10, 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(result_image.image, expected_image)

    def test_addition_rgb_gray(self):
        # Сложение RGB и grayscale изображений
        gray_image = np.ones(self.gray_image.shape, dtype=np.uint8) * 10
        gray_dog_image = DogImage(2, "http://url2", "breed2", gray_image, "original")

        result_image = self.dog_image_rgb + gray_dog_image

        # Результат должен быть 3-канальным
        self.assertEqual(result_image.image.ndim, 3)
        self.assertEqual(result_image.image.shape[:2], self.rgb_image.shape[:2])

    def test_addition_gray_gray(self):
        # Сложение двух grayscale изображений
        same_size_image = np.ones(self.gray_image.shape, dtype=np.uint8) * 10
        other_dog_image = DogImage(2, "http://url2", "breed2", same_size_image, "original")

        result_image = self.dog_image_gray + other_dog_image

        # Размер результата должен совпадать с входным
        self.assertEqual(result_image.image.shape, self.gray_image.shape)

        # Проверяем все пиксели: сумма исходных + 10, с ограничением 255
        expected_image = np.clip(self.gray_image.astype(np.uint16) + 10, 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(result_image.image, expected_image)

    def test_subtraction_rgb_rgb(self):
        # Вычитание двух RGB изображений
        same_size_image = np.ones(self.rgb_image.shape, dtype=np.uint8) * 10
        other_dog_image = DogImage(2, "http://url2", "breed2", same_size_image, "original")

        result_image = self.dog_image_rgb - other_dog_image

        # Размер результата должен совпадать с входным
        self.assertEqual(result_image.image.shape, self.rgb_image.shape)

        # Проверяем все пиксели: разность исходных - 10, с ограничением 0-255
        expected_image = np.clip(self.rgb_image.astype(np.int16) - 10, 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(result_image.image, expected_image)

    def test_convolution_rgb(self):
        # Свертка RGB изображения с единичным ядром
        kernel = np.array([
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0]
        ], dtype=np.float32)

        result = DogImage.convolution(self.rgb_image, kernel)
        # Свертка с таким ядром не должна сильно изменять изображение
        # (допускаем небольшую погрешность из-за float операций)
        self.assertTrue(np.allclose(result, self.rgb_image, atol=1))

    def test_convolution_gray(self):
        # Свертка grayscale изображения с единичным ядром
        kernel = np.array([
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0]
        ], dtype=np.float32)

        result = DogImage.convolution(self.gray_image, kernel)
        self.assertTrue(np.allclose(result, self.gray_image, atol=1))

    def test_gauss_kernel(self):
        # Проверка создания гауссова ядра
        sigma = 1.0
        kernel = DogImage.gauss_kernel(sigma)

        # Ядро должно быть квадратным
        self.assertEqual(kernel.ndim, 2)
        self.assertEqual(kernel.shape[0], kernel.shape[1])

        # Сумма всех элементов должна быть примерно равна 1
        self.assertAlmostEqual(np.sum(kernel), 1.0, delta=1e-6)

        # Ядро должно быть симметричным
        self.assertTrue(np.allclose(kernel, kernel.T, atol=1e-6))

    def test_edge_detection_selfmade_rgb(self):
        # Проверка самописного детектора границ для RGB
        edges = self.dog_image_rgb.edge_detection(self.rgb_image)

        # Результат должен быть бинарным изображением (0 или 255)
        self.assertEqual(edges.ndim, 2)
        self.assertTrue(np.all(np.isin(edges, [0, 255])))

        # Размер должен совпадать с исходным (без каналов)
        self.assertEqual(edges.shape, self.rgb_image.shape[:2])

    def test_edge_detection_selfmade_gray(self):
        # Проверка самописного детектора границ для grayscale
        edges = self.dog_image_gray.edge_detection(self.gray_image)

        self.assertEqual(edges.ndim, 2)
        self.assertTrue(np.all(np.isin(edges, [0, 255])))
        self.assertEqual(edges.shape, self.gray_image.shape)

    def test_edge_detection_cv(self):
        # Проверка детектора границ OpenCV
        edges = self.dog_image_rgb.edge_detection_cv(self.rgb_image)

        # OpenCV Canny возвращает бинарное изображение
        self.assertEqual(edges.ndim, 2)
        self.assertTrue(np.all(np.isin(edges, [0, 255])))
        self.assertEqual(edges.shape, self.rgb_image.shape[:2])

    def test_properties(self):
        # Проверка геттеров и сеттеров
        self.assertEqual(self.dog_image_rgb.id, 1)
        self.assertEqual(self.dog_image_rgb.url, "http://url")
        self.assertEqual(self.dog_image_rgb.breed, "breed")
        self.assertEqual(self.dog_image_rgb.label, "original")

        # Проверка сеттеров
        self.dog_image_rgb.id = 10
        self.dog_image_rgb.url = "new_url"
        self.dog_image_rgb.breed = "new_breed"
        self.dog_image_rgb.label = "processed"
        self.dog_image_rgb.method = "edge_detection"

        self.assertEqual(self.dog_image_rgb.id, 10)
        self.assertEqual(self.dog_image_rgb.url, "new_url")
        self.assertEqual(self.dog_image_rgb.breed, "new_breed")
        self.assertEqual(self.dog_image_rgb.label, "processed")
        self.assertEqual(self.dog_image_rgb.method, "edge_detection")

    def test_str_repr(self):
        # Проверка строкового представления
        str_repr = str(self.dog_image_rgb)
        self.assertIn("breed", str_repr)
        self.assertIn("http://url", str_repr)

        repr_repr = repr(self.dog_image_rgb)
        self.assertIn("breed", repr_repr)
        self.assertIn("http://url", repr_repr)


if __name__ == '__main__':
    unittest.main()