# 6401fedorovasa

В рамках лабораторной работы была переписано приложение, реализованное в  рамках Л/р №4, добавив в него логирование и модуль тестирования, подготовив пакет к импортированию.  
Все сообщения теперь выводятся через созданный логгер, содержащий handlers для записи логгов __в файл__ app.log (уровень DEBUG; логи подробные, описывающие ход работы асинхронной программы; каждая запись включает время, файл и строку в файле) и __в консоль__ (уровень INFO; логи краткие, без лишних подробностей; старт программы, завершение и ошибки).  

Тесты реализованы для классов CatImage (RGB-BW преобразование, свертка, сложение изображений) и  CatImageProcessor (обращение к API, чтение/запись файла). При реализации некоторых тестов использовались `Mock-объекты`, которые представляют собой тип таких «имитирующих» объектов, реализующих заданные аспекты (часть функционала) моделируемого программного окружения, как правило для задач тестирования.  

В нашем случае создавался Mock-менеджер, который использовался для замены реального запроса к серверу.  

```python
    with patch.object(self.processor, 'fetch_image') as mock_fetch_image:
            mock_fetch_image.return_value = mock_cat_image

            async def run_fetch():
                async with aiohttp.ClientSession() as session:
                    image = await self.processor.fetch_image(session, 1) #вместо self.processor.fetch_image используется mock_fetch_image
                    return image
```
В рамках лабораторной работы мы собрали пакет, используя `__init()__` как фасад, получая нужные модули без указания класса. В init() мы прописали список, который определяет при from package import * и инициализурует эти объекты публичными.
```
__all__ = ['CatImageRGB', 'CatImageGray', 'CatImageProcessor', 'setup_logging']
```

## Интересные особенности
Сейчас у нас main.py лежит все папки catapp и запускается в терминале через ```python -m main ``` или ```python main.py```.
| Команда  |Что происходит | 
| ------------- |:------------------|
| python main.py|Файл main.py запускается как скрипт. Его имя в sys.modules — __main__, и он не считается модулем пакета.|
| python -m main|Python ищет модуль main в sys.path и запускает его как модуль. Имя в sys.modules — main. |

Если мы перенесем main.py  и переименуем в ``__main__.py`` в пакет catapp, то сможем использовать модули из пакета catapp, обращаясь через относительные ссылки ```from catapp import CatImageProcessor, CatImageRGB, CatImageProcessor, setup_logging -> from . import CatImageProcessor, CatImageRGB, CatImageProcessor, setup_logging```  и выполнить запуск пакета как модуля через ```python -m catapp```.


