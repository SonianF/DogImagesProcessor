import logging
import multiprocessing
from catapp import CatImageProcessor, CatImageRGB, CatImageProcessor, setup_logging

import asyncio

setup_logging()
logger = logging.getLogger(__name__)

if __name__ == '__main__':
    multiprocessing.freeze_support()  # Для Windows executables


    async def main():
        limit = int(input("Введите количество изображений: "))
        logger.info("Программа запущена")
        image_processor = CatImageProcessor()

        download_queue = asyncio.Queue()
        originals_queue = asyncio.Queue()
        processed_queue = asyncio.Queue()
        add_queue = asyncio.Queue()
        added_queue = asyncio.Queue()

        tasks = [
            image_processor.fetch_images(download_queue, originals_queue, limit),
            image_processor.process_images(download_queue, processed_queue, add_queue, limit),
            image_processor.add_images(add_queue, added_queue),
            image_processor.write_to_files(originals_queue),
            image_processor.write_to_files(processed_queue),
            image_processor.write_to_files(added_queue)
        ]

        await asyncio.gather(*tasks)

        logger.info("Программа завершена")


    try:
        asyncio.run(main())
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}", exc_info=True)
