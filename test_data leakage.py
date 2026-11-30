from src.dataset import make_three_datasets

data_1, _, _ = make_three_datasets()
data_11, _, _ = make_three_datasets()

array_1, array_11 = [], []

for i in range(10):
    image_path1, label1 = data_1.samples[i]
    image_path11, label11 = data_11.samples[i]

    array_1.append(image_path1)
    array_11.append(image_path11)

if array_1 == array_11:
    print('Распределение путей по датасетам детерминировано')
