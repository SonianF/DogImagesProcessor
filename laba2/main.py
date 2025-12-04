import argparse
import os
import numpy as np
from implementation.dog_image_process import DogImageProcess
from implementation.dog_image import DogImage
import cv2


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Обработка изображений собак с возможностью сложения изображений.",
    )

    subparsers = parser.add_subparsers(dest='command', help='Доступные команды')

    # Команда обработки
    process_parser = subparsers.add_parser('process', help='Загрузка и обработка изображений')
    process_parser.add_argument(
        "method",
        choices=[
            "edge_detection",
            "edge_detection_cv",
            "rgb_to_grayscale",
            "gamma_correction",
            "convolution",
        ],
        help="Методы обработки",
    )
    process_parser.add_argument(
        "n",
        type=int,
        help="Количество изображений для загрузки с сайта",
    )

    args = parser.parse_args()

    downloader = DogImageProcess()
    data = downloader.API_access(path="API_KEY.env", url="https://api.thedogapi.com/v1/images/search", n=args.n)

    # Скачивание изображения
    downloaded_images = downloader.download_image(data)

    # Обработка изображения
    processor = DogImageProcess(dogs=downloaded_images)
    processed_images = processor.process_image(args.method)

    processor.sum_and_sub_operations(downloaded_images, processed_images)

if __name__ == "__main__":
    main()