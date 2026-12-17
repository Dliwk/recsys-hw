# ДЗ-2. Статьи Дзена

Роман Трапезников

[Архив из задания](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1) весит 763 МБ. Команды ниже выполняются из `hw2`.

```bash
mkdir -p data
curl -fL 'https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1' -o data/zen_dataset.tar.gz
echo 'fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3  data/zen_dataset.tar.gz' | sha256sum -c -
tar -xzf data/zen_dataset.tar.gz -C data zen_dataset/user_ratings.gz zen_dataset/item_meta.gz
```

В `user_ratings.gz` лежат два словаря оценок на пользователя. В `item_meta.gz` нужны идентификатор, заголовок и текст статьи. Первый запуск `experiments.ipynb` сохраняет разреженные матрицы в `data/ratings/`. При замене исходных файлов нужно убрать старый кеш.

## Запуск на Linux с Python 3.12

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 experiments.ipynb
```

Из 75 910 строк выбираются 16 000 без возвращения через `default_rng(42).choice`. У выбранных пользователей сохраняются исходные тестовые оценки. В каталог входят статьи, получившие хотя бы 20 единиц в исторической части train. Числа до и после отбора приведены в разделах 1, 2 и 5 ноутбука.
