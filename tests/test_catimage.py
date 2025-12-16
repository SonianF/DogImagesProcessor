import unittest
import numpy as np
from catapp import CatImageRGB, CatImageGray


class TestCatImageRGB(unittest.TestCase):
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
        self.cat_image_rgb = CatImageRGB(1, "http://url", "breed", self.rgb_image)

    def tearDown(self):
        # Явно удаляем созданные объекты
        del self.rgb_image
        del self.cat_image_rgb

    def test_rgb_to_grayscale_selfmade(self):
        # Проверка преобразования RGB в grayscale самописным методом
        grayscale = self.cat_image_rgb._rgb_to_grayscale_selfmade(self.rgb_image)

        # Проверяем, что результат 2D массив и что число каналов равно 1
        self.assertEqual(grayscale.ndim, 2)
        self.assertEqual(grayscale.shape, self.rgb_image.shape[:2])

        # Проверяем примерное значение пикселя (ручной расчет для (0,0) например)
        expected_pixel_00 = int(0.2989 * 30 + 0.5870 * 20 + 0.1140 * 10)
        self.assertAlmostEqual(grayscale[0, 0].item(), expected_pixel_00, delta=2)

    def test_addition_images(self):
        # второе изображения такого же размера, как первое (заполнено 10)
        same_size_image = np.ones(self.rgb_image.shape, dtype=np.uint8) * 10
        other_cat_image = CatImageRGB(2, "http://url2", "breed2", same_size_image)

        result_image = self.cat_image_rgb + other_cat_image

        # Размер результата должен совпадать с входным
        self.assertEqual(result_image.image.shape, self.rgb_image.shape)

        # Проверяем все пиксели: сумма исходных + 10, с ограничением 255
        expected_image = np.clip(self.rgb_image.astype(np.uint16) + 10, 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(result_image.image, expected_image)

    def test_convolution(self):
        kernel = np.array([[0, 0, 0],
                           [0, 1, 0],
                           [0, 0, 0]], dtype=np.float32)  # Ядро "единичный импульс"

        result = CatImageRGB._convolution(self.rgb_image, kernel)
        # Свертка с таким ядром не изменяет изображение, проверяем это
        self.assertTrue(np.allclose(result, self.rgb_image))


class TestCatImageGray(unittest.TestCase):
    def setUp(self):
        self.gray_image = np.array([[10, 20, 30],
                                    [40, 50, 60],
                                    [70, 80, 90]], dtype=np.uint8)
        self.cat_image_gray = CatImageGray(10, "http://url_gray", "gray_breed", self.gray_image)

    def tearDown(self):
        # Явно удаляем созданные объекты
        del self.gray_image
        del self.cat_image_gray

    def test_to_rgb(self):
        rgb_image = self.cat_image_gray._to_rgb(self.cat_image_gray.image)
        # Проверяем, что результат трехканальный и равен по каналам исходному ч/б
        self.assertEqual(rgb_image.shape[2], 3)
        for c in range(3):
            self.assertTrue(np.array_equal(rgb_image[:, :, c], self.cat_image_gray.image))

    def test_addition_images(self):
        # второе изображения такого же размера, как первое (заполнено 10)
        same_size_image = np.ones(self.gray_image.shape, dtype=np.uint8) * 10
        other_cat_image = CatImageGray(2, "http://url2", "breed2", same_size_image)

        result_image = self.cat_image_gray + other_cat_image

        # Размер результата должен совпадать с входным
        self.assertEqual(result_image.image.shape, self.gray_image.shape)

        # Проверяем все пиксели: сумма исходных + 10, с ограничением 255
        expected_image = np.clip(self.gray_image.astype(np.uint16) + 10, 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(result_image.image, expected_image)

    def test_convolution(self):
        kernel = np.array([[0, 0, 0],
                           [0, 1, 0],
                           [0, 0, 0]], dtype=np.float32)  # Ядро "единичный импульс"

        result = CatImageGray._convolution(self.gray_image, kernel)
        # Свертка с таким ядром не изменяет изображение, проверяем это
        self.assertTrue(np.allclose(result, self.gray_image))


if __name__ == '__main__':
    unittest.main()
