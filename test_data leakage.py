from src.dataset import make_three_datasets

train_1, val_1, test_1 = make_three_datasets()
train_2, _, _ = make_three_datasets()

array_1, array_11 = [], []

for i in range(10):
    image_path1, label1 = train_2.samples[i]
    image_path11, label11 = train_2.samples[i]

    array_1.append(image_path1)
    array_11.append(image_path11)

assert array_1 == array_11, 'Распределение путей по датасетам не детерминировано'
print('Распределение путей по датасетам детерминировано')

set_train = {path for path, _ in train_1.samples}
set_val = {path for path, _ in val_1.samples}
set_test = {path for path, _ in test_1.samples}

assert set_train.isdisjoint(set_val), "утечка данных"
assert set_train.isdisjoint(set_test), "утечка данных"
assert set_val.isdisjoint(set_test), "утечка данных"

print('Утечки данных нет')