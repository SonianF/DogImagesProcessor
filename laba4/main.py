import argparse
import asyncio
import multiprocessing
import os
import numpy as np
from colorama import init, Fore

from implementation.async_dog_image_process import DogImageProcess
import cv2

if __name__ == '__main__':
    # multiprocessing.freeze_support()  # Для Windows executables
    async def main():
        init(autoreset=True)  # инициализация colorama

        limit = int(input(Fore.BLUE + "Введите количество изображений: "))

        image_processor = DogImageProcess()
        await image_processor.fetch_API("API_KEY.env")

        download_queue = asyncio.Queue()
        originals_queue = asyncio.Queue()
        processed_queue = asyncio.Queue()
        add_queue = asyncio.Queue()
        added_queue = asyncio.Queue()

        tasks = [
            image_processor.fetch_images(url="https://api.thedogapi.com/v1/images/search", download_queue_for_processing=download_queue, download_queue_for_saving=originals_queue, limit=limit),
            image_processor.process_images(download_queue, processed_queue, add_queue, limit),
            image_processor.add_images(add_queue, added_queue),
            image_processor.save_image(originals_queue),
            image_processor.save_image(processed_queue),
            image_processor.save_image(added_queue)
        ]

        await asyncio.gather(*tasks) #здесь возвращаются результаты работы


    asyncio.run(main())
